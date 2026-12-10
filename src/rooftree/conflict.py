"""Trees that shade good solar roofs, and tract classes for planting and solar.

Conflict faces are usable roof faces that lose at least conflict_loss_pct of their
yearly sun to trees (from `rooftree solar`). A crown is linked to a face when its
treetop is above the roof, inside the shading arc (bearing from the roof) and within
shadow_factor x its height above the roof. Tracts are split at the median of the
tree priority score and of usable solar output per km2 of land.
"""

from __future__ import annotations

import time

import numpy as np

from rooftree.config import Settings
from rooftree.grid import grid_dir, log_run

# --- rules ---------------------------------------------------------------


def can_shade(dist_m, rise_m, bearing, factor: float, arc_from: float, arc_to: float):
    """True where a treetop can shade the face.

    NaN bearing = treetop over the face itself (counted).
    """
    d = np.asarray(dist_m, dtype="float64")
    r = np.asarray(rise_m, dtype="float64")
    b = np.asarray(bearing, dtype="float64")
    over = np.isnan(b)
    in_arc = (np.nan_to_num(b) >= arc_from) & (np.nan_to_num(b) <= arc_to)
    return (r > 0) & (d <= factor * r) & (over | in_arc)


def shade_weight(dist_m, rise_m, diameter_m) -> np.ndarray:
    """Rough sky share of a crown seen from the face: (rise / d) x (diameter / d)."""
    d = np.maximum(np.asarray(dist_m, dtype="float64"), 1.0)
    r = np.clip(np.asarray(rise_m, dtype="float64"), 0.0, None)
    return r / d * np.asarray(diameter_m, dtype="float64") / d


def main_shaders(face_key, share, min_share: float) -> np.ndarray:
    """True for the largest share per face and for any share >= min_share."""
    import pandas as pd

    s = pd.Series(np.asarray(share, dtype="float64"))
    top = s.groupby(np.asarray(face_key)).transform("max").to_numpy()
    return (s.to_numpy() >= top) | (s.to_numpy() >= min_share)


def rate(removed, canopy_km2) -> float:
    c = float(np.sum(canopy_km2))
    return float(np.sum(removed)) / c if c else float("nan")


def gap_test(removed, canopy_km2, high, n: int = 10000, seed: int = 42) -> dict:
    """Removed crowns per km2 canopy, high vs low need tracts.

    p: two-sided permutation test (need labels shuffled across tracts).
    ci: 95% bootstrap interval of the high / low ratio (tracts resampled within each group).
    """
    r = np.asarray(removed, dtype="float64")
    c = np.asarray(canopy_km2, dtype="float64")
    h = np.asarray(high, dtype=bool)
    hi, lo = rate(r[h], c[h]), rate(r[~h], c[~h])
    rng = np.random.default_rng(seed)

    # permutation: same number of high tracts, labels at random
    idx = np.argsort(rng.random((n, len(r))), axis=1)[:, : h.sum()]
    mask = np.zeros((n, len(r)), dtype=bool)
    np.put_along_axis(mask, idx, True, axis=1)
    rh = (mask * r).sum(1) / (mask * c).sum(1)
    rl = (~mask * r).sum(1) / (~mask * c).sum(1)
    p = float((np.abs(rh - rl) >= abs(hi - lo)).mean())

    # bootstrap of the ratio
    bh = rng.integers(0, h.sum(), (n, h.sum()))
    bl = rng.integers(0, (~h).sum(), (n, (~h).sum()))
    ratio = (r[h][bh].sum(1) / c[h][bh].sum(1)) / (r[~h][bl].sum(1) / c[~h][bl].sum(1))
    lo_ci, hi_ci = np.percentile(ratio, [2.5, 97.5])
    return {
        "rate_high": round(hi, 1),
        "rate_low": round(lo, 1),
        "ratio": round(hi / lo, 3) if lo else None,
        "ci95": [round(float(lo_ci), 3), round(float(hi_ci), 3)],
        "p": round(p, 4),
        "tracts_high": int(h.sum()),
        "tracts_low": int((~h).sum()),
        "n": n,
    }


# --- steps ---------------------------------------------------------------


def select_faces(eng, c) -> int:
    from sqlalchemy import text

    with eng.begin() as con:
        con.execute(text("DELETE FROM results.shade_links"))
        con.execute(text("DELETE FROM results.conflict_faces"))
        n = con.execute(
            text(
                """
                INSERT INTO results.conflict_faces (bid, face_id, level, tree_loss_pct, kwh_lost)
                SELECT bid, face_id,
                       CASE WHEN tree_loss_pct >= :sev THEN 'severe' ELSE 'conflict' END,
                       tree_loss_pct,
                       kwh_year_no_trees - kwh_year
                FROM results.roof_solar
                WHERE usable AND tree_loss_pct >= :con
                """
            ),
            {"con": c.conflict_loss_pct, "sev": c.severe_loss_pct},
        ).rowcount
    return n


def candidates(eng, radius_m: float):
    """Treetops within radius_m of each conflict face."""
    import pandas as pd
    from sqlalchemy import text

    q = """
        SELECT f.bid, f.face_id, f.level, f.kwh_lost, g.elev_m,
               t.tree_id, ST_X(t.geom) AS x, ST_Y(t.geom) AS y,
               cr.height_m, cr.diameter_m,
               ST_Distance(g.geom, t.geom) AS dist_m,
               degrees(ST_Azimuth(ST_ClosestPoint(g.geom, t.geom), t.geom)) AS bearing_deg
        FROM results.conflict_faces f
        JOIN geom.roof_faces g USING (bid, face_id)
        JOIN geom.treetops t ON ST_DWithin(g.geom, t.geom, :r)
        JOIN geom.crowns cr ON cr.tree_id = t.tree_id
    """
    with eng.connect() as con:
        return pd.read_sql(text(q), con, params={"r": float(radius_m)})


def sample_ground(dtm_path, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """DTM elevation at points; NaN outside or on nodata."""
    import rasterio

    with rasterio.open(dtm_path) as ds:
        v = np.array([s[0] for s in ds.sample(zip(x, y, strict=True))], dtype="float64")
        if ds.nodata is not None:
            v[v == ds.nodata] = np.nan
    return v


def link_crowns(cfg: Settings, eng) -> dict:
    """Fill results.shade_links and the link count per conflict face."""
    from sqlalchemy import text

    c = cfg.conflict
    dtm = grid_dir(cfg) / "bronx_dtm.tif"
    if not dtm.exists():
        raise RuntimeError(f"{dtm} missing; run `rooftree grid mosaic`")
    # beyond the horizon search distance no shade was counted in the solar step
    df = candidates(eng, cfg.solar.max_dist_m)
    out = {"pairs": len(df)}
    if df.empty:
        return {**out, "links": 0}

    tops = df.drop_duplicates("tree_id")[["tree_id", "x", "y"]]
    ground = sample_ground(dtm, tops["x"].to_numpy(), tops["y"].to_numpy())
    df = df.merge(tops.assign(ground=ground)[["tree_id", "ground"]], on="tree_id")
    df["rise_m"] = df["ground"] + df["height_m"] - df["elev_m"]
    keep = can_shade(
        df["dist_m"], df["rise_m"], df["bearing_deg"], c.shadow_factor, c.arc_from_deg, c.arc_to_deg
    )
    df = df[keep].copy()

    df["w"] = shade_weight(df["dist_m"], df["rise_m"], df["diameter_m"])
    df["share"] = df["w"] / df.groupby(["bid", "face_id"])["w"].transform("sum")
    df["kwh_lost"] = df["share"] * df["kwh_lost"]
    key = df["bid"].astype(str) + "_" + df["face_id"].astype(str)
    df["main"] = main_shaders(key, df["share"], c.main_min_share)
    cols = [
        "bid", "face_id", "tree_id", "level", "dist_m", "bearing_deg", "rise_m", "share",
        "kwh_lost", "main",
    ]  # fmt: skip
    df[cols].to_sql(
        "shade_links",
        eng,
        schema="results",
        if_exists="append",
        index=False,
        method="multi",
        chunksize=5000,
    )
    with eng.begin() as con:
        con.execute(
            text(
                "UPDATE results.conflict_faces f SET links = coalesce(k.n, 0) FROM "
                "(SELECT f2.bid, f2.face_id, count(l.tree_id) AS n FROM results.conflict_faces f2 "
                "LEFT JOIN results.shade_links l USING (bid, face_id) "
                "GROUP BY f2.bid, f2.face_id) k "
                "WHERE f.bid = k.bid AND f.face_id = k.face_id"
            )
        )
    out["links"] = len(df)
    out["main_links"] = int(df["main"].sum())
    # share of each face's tree loss carried by its main shaders
    main_share = df[df["main"]].groupby(["bid", "face_id"])["share"].sum()
    out["main_share_median"] = round(float(main_share.median()), 2)
    out["no_ground"] = int(np.isnan(ground).sum())
    return out


def crown_roles(cfg: Settings, eng) -> None:
    from sqlalchemy import text

    from rooftree.trees import street_tree_filter

    with eng.begin() as con:
        cols = {
            r[0]
            for r in con.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'raw' AND table_name = 'trees'"
                )
            )
        }
        where, _ = street_tree_filter(cols, cfg.trees.survey_date)
        con.execute(text("DELETE FROM results.crown_role"))
        # filter text comes from known column names and a validated date
        con.execute(
            text(
                f"""
                INSERT INTO results.crown_role (
                    tree_id, height_m, area_m2, shades_solar, shades_severe, kwh_lost,
                    removed, change_status, street_tree, role, main_shader
                )
                WITH l AS (
                    SELECT tree_id, bool_or(level = 'severe') AS severe, sum(kwh_lost) AS kwh,
                           bool_or(main) AS main
                    FROM results.shade_links GROUP BY tree_id
                ),
                st AS (
                    SELECT DISTINCT c.tree_id
                    FROM geom.crowns c JOIN raw.trees p ON ST_Intersects(c.geom, p.geom)
                    WHERE {where}
                )
                SELECT c.tree_id, c.height_m, c.area_m2,
                       l.tree_id IS NOT NULL,
                       coalesce(l.severe, false),
                       coalesce(l.kwh, 0),
                       coalesce(ch.status = ANY(:removed), false),
                       ch.status,
                       st.tree_id IS NOT NULL,
                       CASE WHEN l.tree_id IS NOT NULL THEN 'shades_solar'
                            WHEN ch.status = ANY(:removed) THEN 'removed'
                            WHEN st.tree_id IS NOT NULL THEN 'street_tree'
                            ELSE 'other' END,
                       coalesce(l.main, false)
                FROM geom.crowns c
                LEFT JOIN l ON l.tree_id = c.tree_id
                LEFT JOIN results.crown_change ch ON ch.tree_id = c.tree_id
                LEFT JOIN st ON st.tree_id = c.tree_id
                """
            ),
            {"removed": list(cfg.conflict.removed_status)},
        )


TRACT_SQL = """
DROP TABLE IF EXISTS results.tract_conflict;
CREATE TABLE results.tract_conflict AS
WITH ts AS (
    SELECT id, geoid, coalesce(ranked, false) AS ranked, priority, population,
           land_m2, canopy_pct, solar_kwh_year,
           land_m2 * canopy_pct / 100 AS canopy_m2,
           -- kWh per m2 of land x 1000 = MWh per km2
           CASE WHEN land_m2 > 0 THEN 1000 * solar_kwh_year / land_m2 END AS solar_mwh_km2,
           geom
    FROM results.tract_stats
),
med AS (
    SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY priority) AS need_med,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY solar_mwh_km2) AS solar_med
    FROM ts WHERE ranked
),
f AS (
    SELECT ts.geoid, count(*) AS conflict_faces,
           count(*) FILTER (WHERE cf.level = 'severe') AS severe_faces,
           sum(cf.kwh_lost) AS kwh_lost
    FROM results.conflict_faces cf
    JOIN geom.roof_faces g USING (bid, face_id)
    JOIN ts ON ST_Within(ST_PointOnSurface(g.geom), ts.geom)
    GROUP BY ts.geoid
),
cr AS (
    SELECT ts.geoid,
           count(*) FILTER (WHERE r.shades_solar) AS conflict_trees,
           count(*) FILTER (WHERE r.main_shader) AS main_shaders,
           count(*) FILTER (WHERE r.removed) AS removed_trees,
           coalesce(sum(r.area_m2) FILTER (WHERE r.removed), 0) AS removed_m2
    FROM results.crown_role r
    JOIN geom.treetops t USING (tree_id)
    JOIN ts ON ST_Within(t.geom, ts.geom)
    GROUP BY ts.geoid
),
k AS (
    SELECT ts.*,
           CASE WHEN ts.ranked THEN ts.priority >= med.need_med END AS need_high,
           CASE WHEN ts.ranked THEN ts.solar_mwh_km2 >= med.solar_med END AS solar_high
    FROM ts CROSS JOIN med
)
SELECT k.id, k.geoid, k.ranked, k.population, k.priority, k.need_high,
       k.solar_mwh_km2, k.solar_high,
       CASE WHEN NOT k.ranked THEN 'not_ranked'
            WHEN k.need_high AND k.solar_high THEN 'coordinate'
            WHEN k.need_high THEN 'plant_first'
            WHEN k.solar_high THEN 'solar_first'
            ELSE 'maintain' END AS tract_class,
       k.land_m2, k.canopy_m2,
       coalesce(f.conflict_faces, 0) AS conflict_faces,
       coalesce(f.severe_faces, 0) AS severe_faces,
       coalesce(f.kwh_lost, 0) AS kwh_lost,
       coalesce(cr.conflict_trees, 0) AS conflict_trees,
       coalesce(cr.main_shaders, 0) AS main_shaders,
       coalesce(cr.removed_trees, 0) AS removed_trees,
       coalesce(cr.removed_m2, 0) AS removed_m2,
       CASE WHEN k.canopy_m2 > 0 THEN coalesce(cr.removed_trees, 0) / (k.canopy_m2 / 1e6) END
         AS removed_per_canopy_km2,
       k.geom
FROM k LEFT JOIN f USING (geoid) LEFT JOIN cr USING (geoid);
ALTER TABLE results.tract_conflict ADD PRIMARY KEY (id);
CREATE INDEX ON results.tract_conflict USING gist (geom);
"""


def tract_table(eng) -> None:
    from sqlalchemy import text

    with eng.begin() as con:
        for stmt in (s.strip() for s in TRACT_SQL.split(";")):
            if stmt:
                con.execute(text(stmt))


def summary(eng, c) -> dict:
    import pandas as pd
    from sqlalchemy import text

    with eng.connect() as con:
        faces = con.execute(
            text(
                "SELECT count(*), count(*) FILTER (WHERE level = 'severe'), "
                "count(*) FILTER (WHERE links = 0), coalesce(sum(kwh_lost), 0) "
                "FROM results.conflict_faces"
            )
        ).one()
        crowns = con.execute(
            text(
                "SELECT count(*) FILTER (WHERE shades_solar), "
                "count(*) FILTER (WHERE shades_solar AND removed), "
                "count(*) FILTER (WHERE shades_solar AND street_tree), "
                "count(*) FILTER (WHERE removed), "
                "count(*) FILTER (WHERE main_shader), "
                "count(*) FILTER (WHERE main_shader AND street_tree), "
                "count(*) FILTER (WHERE main_shader AND removed) "
                "FROM results.crown_role"
            )
        ).one()
    t = pd.read_sql("SELECT * FROM results.tract_conflict", eng).drop(columns="geom")
    for col in ("canopy_m2", "removed_trees", "kwh_lost", "population", "main_shaders"):
        t[col] = pd.to_numeric(t[col], errors="coerce")

    def per_km2(g):
        km2 = g["canopy_m2"].sum() / 1e6
        return round(float(g["removed_trees"].sum() / km2), 1) if km2 else None

    by_class = {}
    for name, g in t.groupby("tract_class"):
        by_class[name] = {
            "tracts": len(g),
            "population": int(g["population"].fillna(0).sum()),
            "conflict_faces": int(g["conflict_faces"].sum()),
            "severe_faces": int(g["severe_faces"].sum()),
            "conflict_trees": int(g["conflict_trees"].sum()),
            "main_shaders": int(g["main_shaders"].sum()),
            "removed_trees": int(g["removed_trees"].sum()),
            "removed_per_canopy_km2": per_km2(g),
            "mwh_lost": round(float(g["kwh_lost"].sum()) / 1000, 1),
        }
    r = t[t["ranked"].fillna(False).astype(bool) & (t["canopy_m2"] > 0)]
    gap = gap_test(
        r["removed_trees"].to_numpy(),
        r["canopy_m2"].to_numpy() / 1e6,
        r["need_high"].fillna(False).astype(bool).to_numpy(),
        c.test_n,
        c.seed,
    )
    return {
        "faces": int(faces[0]),
        "severe": int(faces[1]),
        "faces_no_link": int(faces[2]),
        "mwh_lost": round(float(faces[3]) / 1000, 1),
        "shading_crowns": int(crowns[0]),
        "shading_removed": int(crowns[1]),
        "shading_street": int(crowns[2]),
        "removed_crowns": int(crowns[3]),
        "main_shaders": int(crowns[4]),
        "main_street": int(crowns[5]),
        "main_removed": int(crowns[6]),
        "by_class": by_class,
        "need_gap": gap,
    }


# --- command -------------------------------------------------------------


def make_conflict(cfg: Settings) -> dict:
    """Conflict faces, crown links, crown roles, tract classes and the summary."""
    from rooftree import db

    eng = db.engine(cfg.db)
    t0 = time.time()
    print("conflict faces ...")
    res = {"selected": select_faces(eng, cfg.conflict)}
    print("crown links ...")
    res["links"] = link_crowns(cfg, eng)
    print("crown roles ...")
    crown_roles(cfg, eng)
    print("tract classes ...")
    tract_table(eng)
    print("summary and need-gap test ...")
    res.update(summary(eng, cfg.conflict))
    res["minutes"] = round((time.time() - t0) / 60, 1)
    log_run(eng, "conflict", {**cfg.conflict.model_dump(), **res})
    return res
