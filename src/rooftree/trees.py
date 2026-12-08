"""M5: tree crowns from the CHM and canopy equity per Census tract.

Treetops are local maxima of the smoothed CHM, searched with a window that grows
with tree height. Crowns are grown from the tops by watershed segmentation inside
canopy cells. Tract statistics combine canopy, crowns, street trees, income,
population, heat vulnerability and roof solar into one table with a planting
priority score (percentile ranks).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from rooftree.config import Settings
from rooftree.grid import NODATA, grid_dir, grid_tiles, log_run

# --- treetops and crowns -------------------------------------------------


def window_radius(height: np.ndarray, p: dict) -> np.ndarray:
    """Search radius in metres for each cell, from its height."""
    r = p["window_base_m"] + p["window_per_m"] * height
    return np.clip(r, p["window_min_m"], p["window_max_m"])


def find_tops(chm: np.ndarray, res: float, p: dict):
    """Row and column of each treetop, and the smoothed CHM."""
    from scipy.ndimage import gaussian_filter, label, maximum_filter, maximum_position

    h = np.nan_to_num(chm, nan=0.0).astype("float32")
    sm = gaussian_filter(h, sigma=p["smooth_sigma_m"] / res)
    radii = np.arange(p["window_min_m"], p["window_max_m"] + 1e-6, 1.0)
    # each cell uses the window of its nearest radius class
    cls = np.abs(window_radius(sm, p)[..., None] - radii).argmin(axis=-1)
    peak = np.zeros(h.shape, dtype=bool)
    for i, rad in enumerate(radii):
        size = 2 * int(round(rad / res)) + 1
        mf = maximum_filter(sm, size=size, mode="nearest")
        peak |= (cls == i) & (sm >= mf)
    peak &= (h > 0) & (h >= p["min_height_m"])
    # flat tops give several equal cells; keep one per patch
    lab, n = label(peak, structure=np.ones((3, 3), bool))
    if n == 0:
        return np.empty(0, int), np.empty(0, int), sm
    pos = np.array(maximum_position(sm, lab, index=np.arange(1, n + 1)))
    return pos[:, 0], pos[:, 1], sm


def grow_crowns(chm: np.ndarray, sm: np.ndarray, rows, cols) -> np.ndarray:
    """Crown label per cell (1..n in the order of the tops), 0 outside crowns."""
    from skimage.segmentation import watershed

    markers = np.zeros(chm.shape, dtype=np.int32)
    markers[rows, cols] = np.arange(1, len(rows) + 1)
    canopy = np.nan_to_num(chm, nan=0.0) > 0
    return watershed(-sm, markers, mask=canopy)


def crown_polygons(labels: np.ndarray, keep: np.ndarray, transform) -> dict:
    """MultiPolygon per kept label."""
    from rasterio.features import shapes
    from shapely.geometry import MultiPolygon, shape
    from shapely.ops import unary_union

    parts: dict[int, list] = {}
    mask = np.isin(labels, keep)
    for g, v in shapes(labels.astype("int32"), mask=mask, transform=transform):
        parts.setdefault(int(v), []).append(shape(g))
    out = {}
    for k, polys in parts.items():
        u = unary_union(polys)
        out[k] = u if u.geom_type == "MultiPolygon" else MultiPolygon([u])
    return out


# --- worker --------------------------------------------------------------


def run_tile(job: dict) -> dict:
    """Worker process: treetops and crowns whose top lies in one tile."""
    import rasterio
    from rasterio.windows import from_bounds
    from scipy.ndimage import maximum

    p = job["params"]
    t0 = time.time()
    x0, y0, x1, y1 = job["bounds"]
    m = p["margin_m"]
    with rasterio.open(job["chm"]) as src:
        win = from_bounds(x0 - m, y0 - m, x1 + m, y1 + m, transform=src.transform)
        win = win.round_offsets().round_lengths()
        tr = src.window_transform(win)
        a = src.read(1, window=win, boundless=True, fill_value=NODATA).astype("float32")
    chm = np.where(a == NODATA, np.nan, a)
    res = abs(tr.a)
    rows, cols, sm = find_tops(chm, res, p)
    if len(rows) == 0:
        return {"tile_id": job["tile_id"], "trees": [], "seconds": round(time.time() - t0, 1)}

    labels = grow_crowns(chm, sm, rows, cols)
    xs, ys = tr * (cols + 0.5, rows + 0.5)
    xs, ys = np.asarray(xs), np.asarray(ys)
    # tops in the tile core own their crowns; margin tops only shape the neighbours
    core = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
    keep = np.nonzero(core)[0] + 1
    h = np.nan_to_num(chm, nan=0.0)
    hmax = np.asarray(maximum(h, labels, index=keep))
    cells = np.bincount(labels.ravel(), minlength=len(rows) + 1)[keep]
    polys = crown_polygons(labels, keep, tr)
    trees = []
    for n, (k, hk, ck) in enumerate(zip(keep, hmax, cells, strict=True), start=1):
        area = float(ck) * res**2
        g = polys.get(int(k))
        trees.append(
            {
                "tree_id": f"{job['tile_id']}_{n:05d}",
                "tile_id": job["tile_id"],
                "x": float(xs[k - 1]),
                "y": float(ys[k - 1]),
                "height_m": round(float(hk), 2),
                "area_m2": area,
                "diameter_m": round(2 * np.sqrt(area / np.pi), 2),
                "wkb": None if g is None else g.wkb,
            }
        )
    return {"tile_id": job["tile_id"], "trees": trees, "seconds": round(time.time() - t0, 1)}


# --- database: tiles -----------------------------------------------------


def done_tiles(eng) -> set[str]:
    from sqlalchemy import text

    with eng.connect() as con:
        q = "SELECT tile_id FROM results.tree_tiles WHERE error IS NULL"
        return {r[0] for r in con.execute(text(q))}


def save_tile(eng, out: dict, crs: int) -> None:
    from sqlalchemy import text

    t = out["tile_id"]
    with eng.begin() as con:
        con.execute(text("DELETE FROM geom.crowns WHERE tile_id = :t"), {"t": t})
        con.execute(text("DELETE FROM geom.treetops WHERE tile_id = :t"), {"t": t})
        if out["trees"]:
            top_keys = ("tree_id", "tile_id", "height_m", "x", "y")
            tops = [{k: r[k] for k in top_keys} for r in out["trees"]]
            con.execute(
                text(
                    "INSERT INTO geom.treetops (tree_id, tile_id, height_m, geom) VALUES "
                    f"(:tree_id, :tile_id, :height_m, ST_SetSRID(ST_MakePoint(:x, :y), {crs}))"
                ),
                tops,
            )
            keys = ("tree_id", "tile_id", "height_m", "area_m2", "diameter_m", "wkb")
            rows = [{k: r[k] for k in keys} for r in out["trees"] if r["wkb"] is not None]
            if rows:
                con.execute(
                    text(
                        "INSERT INTO geom.crowns (tree_id, tile_id, height_m, area_m2, "
                        "diameter_m, geom) VALUES (:tree_id, :tile_id, :height_m, :area_m2, "
                        f":diameter_m, ST_Multi(ST_GeomFromWKB(:wkb, {crs})))"
                    ),
                    rows,
                )
        record_tile(con, t, len(out["trees"]), out["seconds"], None)


def record_tile(con, tid, trees, seconds, error) -> None:
    from sqlalchemy import text

    con.execute(
        text(
            "INSERT INTO results.tree_tiles (tile_id, trees, seconds, error) "
            "VALUES (:t, :n, :s, :e) ON CONFLICT (tile_id) DO UPDATE SET "
            "trees = EXCLUDED.trees, seconds = EXCLUDED.seconds, "
            "error = EXCLUDED.error, done_at = now()"
        ),
        {"t": tid, "n": trees, "s": seconds, "e": error},
    )


def reset(eng) -> None:
    from sqlalchemy import text

    with eng.begin() as con:
        for t in ("geom.crowns", "geom.treetops", "results.tree_tiles"):
            con.execute(text(f"TRUNCATE {t}"))


# --- street-tree check ---------------------------------------------------


def street_tree_filter(columns: set[str], survey_date: str) -> tuple[str, list[str]]:
    """WHERE clause for raw.trees: living full trees planted before the survey."""
    where, notes = ["TRUE"], []
    if "tpstructure" in columns:
        where.append("tpstructure ILIKE 'Full'")
        notes.append("structure Full")
    if "tpcondition" in columns:
        where.append("coalesce(tpcondition, '') NOT ILIKE 'Dead'")
        notes.append("not dead")
    if "planteddate" in columns:
        where.append(f"(planteddate IS NULL OR left(planteddate::text, 10) < '{survey_date}')")
        notes.append(f"planted before {survey_date}")
    return " AND ".join(where), notes


def dbh_sql(columns: set[str]) -> str:
    if "dbh" not in columns:
        return "NULL::numeric"
    return "NULLIF(regexp_replace(dbh::text, '[^0-9.]', '', 'g'), '')::numeric"


def detection(eng, match_m: float, survey_date: str) -> dict:
    """Street-tree points against the LiDAR trees.

    top: a treetop within match_m of the trunk point.
    near: a crown polygon within match_m (canopy seen at or beside the trunk).
    crown: the point lies inside a crown polygon.
    shared: that crown also holds another trunk point (neighbouring trees merged).
    """
    from sqlalchemy import text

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
        where, notes = street_tree_filter(cols, survey_date)
        # temporary table per connection; DDL takes no bind parameters
        con.execute(text("DROP TABLE IF EXISTS tmp_tree_match"))
        con.execute(
            text(
                f"""
                CREATE TEMP TABLE tmp_tree_match AS
                WITH pts AS (
                    SELECT p.geom, {dbh_sql(cols)} AS dbh
                    FROM raw.trees p, (SELECT ST_Union(geom) AS geom FROM raw.boundary) b
                    WHERE ST_Intersects(p.geom, b.geom) AND {where}
                )
                SELECT dbh,
                       EXISTS (SELECT 1 FROM geom.treetops t
                               WHERE ST_DWithin(t.geom, pts.geom, {float(match_m)})) AS hit,
                       EXISTS (SELECT 1 FROM geom.crowns c
                               WHERE ST_DWithin(c.geom, pts.geom, {float(match_m)})) AS near,
                       (SELECT c.tree_id FROM geom.crowns c
                        WHERE ST_Intersects(c.geom, pts.geom) LIMIT 1) AS crown
                FROM pts
                """
            )
        )
        rows = con.execute(
            text(
                """
                WITH k AS (SELECT crown, count(*) AS n FROM tmp_tree_match
                           WHERE crown IS NOT NULL GROUP BY crown)
                SELECT CASE WHEN dbh IS NULL THEN 'unknown'
                            WHEN dbh < 6 THEN 'a: under 6 in'
                            WHEN dbh < 12 THEN 'b: 6-12 in'
                            WHEN dbh < 24 THEN 'c: 12-24 in'
                            ELSE 'd: 24 in and over' END AS dbh_class,
                       count(*),
                       count(*) FILTER (WHERE hit),
                       count(*) FILTER (WHERE m.crown IS NOT NULL),
                       count(*) FILTER (WHERE k.n >= 2),
                       count(*) FILTER (WHERE near)
                FROM tmp_tree_match m LEFT JOIN k USING (crown)
                GROUP BY 1 ORDER BY 1
                """
            )
        ).all()
        multi, with_pts = con.execute(
            text(
                "SELECT count(*) FILTER (WHERE n >= 2), count(*) FROM "
                "(SELECT crown, count(*) AS n FROM tmp_tree_match "
                "WHERE crown IS NOT NULL GROUP BY crown) k"
            )
        ).one()
        con.execute(text("DROP TABLE IF EXISTS tmp_tree_match"))

    def pct(a, b):
        return round(100 * a / b, 1) if b else None

    total = sum(r[1] for r in rows)
    return {
        "filters": notes,
        "points": total,
        "detected_pct": pct(sum(r[2] for r in rows), total),
        "near_crown_pct": pct(sum(r[5] for r in rows), total),
        "in_crown_pct": pct(sum(r[3] for r in rows), total),
        "shared_crown_pct": pct(sum(r[4] for r in rows), total),
        "crowns_with_points": with_pts,
        "crowns_multi": multi,
        # per class: points, % top, % crown within match_m, % inside a crown, % shared crown
        "by_dbh": {
            r[0]: [r[1], pct(r[2], r[1]), pct(r[5], r[1]), pct(r[3], r[1]), pct(r[4], r[1])]
            for r in rows
        },
    }


# --- tract tables --------------------------------------------------------


def tract_land(eng, crs: int):
    """Census tracts clipped to the borough boundary."""
    import geopandas as gpd

    q = (
        "SELECT t.geoid, ST_Multi(ST_CollectionExtract(ST_Intersection(t.geom, b.geom), 3)) "
        "AS geom FROM raw.tracts t, (SELECT ST_Union(geom) AS geom FROM raw.boundary) b "
        "WHERE ST_Intersects(t.geom, b.geom) ORDER BY t.geoid"
    )
    g = gpd.read_postgis(q, eng, geom_col="geom").to_crs(crs)
    return g[~g.geometry.is_empty].reset_index(drop=True)


def tract_canopy(cfg: Settings, eng) -> dict:
    """Land, canopy cells and mean canopy height per tract from the CHM."""
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from rasterio.windows import bounds as win_bounds
    from shapely.geometry import box
    from sqlalchemy import text

    tracts = tract_land(eng, cfg.area.crs)
    n = len(tracts)
    land = np.zeros(n + 1)
    canopy = np.zeros(n + 1)
    hsum = np.zeros(n + 1)
    B = cfg.grid.block_px
    with rasterio.open(grid_dir(cfg) / "bronx_chm.tif") as src:
        cell = abs(src.transform.a) * abs(src.transform.e)
        for row in range(0, src.height, B):
            for col in range(0, src.width, B):
                win = Window(col, row, min(B, src.width - col), min(B, src.height - row))
                hits = tracts.sindex.query(box(*win_bounds(win, src.transform)))
                if not len(hits):
                    continue
                shape = (int(win.height), int(win.width))
                ids = rasterize(
                    ((tracts.geometry.iloc[i], i + 1) for i in hits),
                    out_shape=shape,
                    transform=src.window_transform(win),
                    fill=0,
                    dtype="int32",
                )
                a = src.read(1, window=win)
                ok = (ids > 0) & (a != NODATA) & np.isfinite(a)
                land += np.bincount(ids[ok], minlength=n + 1)
                can = ok & (a > 0)
                canopy += np.bincount(ids[can], minlength=n + 1)
                hsum += np.bincount(ids[can], weights=a[can], minlength=n + 1)
    df = pd.DataFrame(
        {
            "geoid": tracts["geoid"],
            "land_m2": land[1:] * cell,
            "canopy_m2": canopy[1:] * cell,
            "canopy_h_m": np.where(canopy[1:] > 0, hsum[1:] / np.maximum(canopy[1:], 1), None),
        }
    )
    df["canopy_pct"] = np.where(df["land_m2"] > 0, 100 * df["canopy_m2"] / df["land_m2"], None)
    with eng.begin() as con:
        con.execute(text("TRUNCATE results.tract_canopy"))
        con.execute(
            text(
                "INSERT INTO results.tract_canopy (geoid, land_m2, canopy_m2, canopy_pct, "
                "canopy_h_m) VALUES (:geoid, :land_m2, :canopy_m2, :canopy_pct, :canopy_h_m)"
            ),
            [
                {
                    "geoid": str(row.geoid),
                    "land_m2": float(row.land_m2),
                    "canopy_m2": float(row.canopy_m2),
                    "canopy_pct": None if row.canopy_pct is None else float(row.canopy_pct),
                    "canopy_h_m": None if row.canopy_h_m is None else float(row.canopy_h_m),
                }
                for row in df.itertuples()
            ],
        )
    total = float(land[1:].sum())
    return {
        "tracts": n,
        "land_km2": round(total * cell / 1e6, 1),
        "canopy_pct": round(100 * float(canopy[1:].sum()) / total, 1) if total else None,
    }


TRACT_SQL = """
DROP TABLE IF EXISTS results.tract_stats;
CREATE TABLE results.tract_stats AS
WITH b AS (SELECT ST_Union(geom) AS geom FROM raw.boundary),
t AS (
    SELECT rt.geoid,
           CASE WHEN rt.{income}::text ~ '^-?[0-9.]+$'
                THEN rt.{income}::text::double precision END AS income,
           CASE WHEN rt.{population}::text ~ '^-?[0-9.]+$'
                THEN rt.{population}::text::double precision END AS population,
           ST_Multi(ST_CollectionExtract(ST_Intersection(rt.geom, b.geom), 3)) AS geom
    FROM raw.tracts rt, b WHERE ST_Intersects(rt.geom, b.geom)
),
h AS (
    SELECT t.geoid,
           sum(z.hvi * ST_Area(ST_Intersection(t.geom, z.geom)))
             / nullif(sum(ST_Area(ST_Intersection(t.geom, z.geom))), 0) AS hvi
    FROM t JOIN raw.hvi z ON ST_Intersects(t.geom, z.geom) AND z.hvi IS NOT NULL
    GROUP BY t.geoid
),
c AS (
    SELECT t.geoid, count(*) AS crowns, avg(p.height_m) AS tree_h_m
    FROM t JOIN geom.treetops p ON ST_Within(p.geom, t.geom) GROUP BY t.geoid
),
s AS (
    SELECT t.geoid, count(*) AS street_trees
    FROM t JOIN raw.trees p ON ST_Within(p.geom, t.geom) GROUP BY t.geoid
),
so AS (
    SELECT t.geoid, sum(bs.usable_m2) AS usable_m2, sum(bs.kwh_year) AS kwh_year,
           sum(bs.kwh_year_no_trees) AS kwh_year_no_trees
    FROM t
    JOIN raw.buildings bl ON ST_Within(ST_PointOnSurface(bl.geom), t.geom)
    JOIN results.building_solar bs ON bs.bid = bl.bid
    GROUP BY t.geoid
),
base AS (
    SELECT t.geoid, t.income, t.population, h.hvi,
           tc.land_m2, tc.canopy_pct, tc.canopy_h_m,
           coalesce(c.crowns, 0) AS crowns, c.tree_h_m,
           coalesce(s.street_trees, 0) AS street_trees,
           coalesce(so.usable_m2, 0) AS solar_usable_m2,
           coalesce(so.kwh_year, 0) AS solar_kwh_year,
           coalesce(so.kwh_year_no_trees, 0) - coalesce(so.kwh_year, 0) AS solar_tree_loss_kwh,
           (t.population >= {min_pop} AND t.income IS NOT NULL AND h.hvi IS NOT NULL
            AND tc.canopy_pct IS NOT NULL) AS ranked,
           t.geom
    FROM t
    LEFT JOIN h USING (geoid)
    LEFT JOIN results.tract_canopy tc USING (geoid)
    LEFT JOIN c USING (geoid)
    LEFT JOIN s USING (geoid)
    LEFT JOIN so USING (geoid)
),
r AS (
    SELECT *,
           CASE WHEN ranked THEN percent_rank() OVER (PARTITION BY ranked ORDER BY hvi) END
             AS hvi_rank,
           CASE WHEN ranked THEN percent_rank() OVER (PARTITION BY ranked ORDER BY canopy_pct) END
             AS canopy_rank,
           CASE WHEN ranked THEN percent_rank() OVER (PARTITION BY ranked ORDER BY income) END
             AS income_rank
    FROM base
),
p AS (
    SELECT *,
           ({wh} * hvi_rank + {wc} * (1 - canopy_rank) + {wi} * (1 - income_rank))
             / ({wh} + {wc} + {wi}) AS priority
    FROM r
)
SELECT row_number() OVER (ORDER BY geoid)::integer AS id, *,
       CASE WHEN ranked THEN rank() OVER (PARTITION BY ranked ORDER BY priority DESC) END
         AS priority_order
FROM p;
ALTER TABLE results.tract_stats ADD PRIMARY KEY (id);
CREATE INDEX ON results.tract_stats USING gist (geom);
"""


def tract_stats(cfg: Settings, eng) -> dict:
    """Build results.tract_stats and return equity checks."""
    import pandas as pd
    from scipy.stats import spearmanr
    from sqlalchemy import text

    t = cfg.trees
    income, pop = (v.lower() for v in cfg.sources.acs_vars[:2])
    # numbers come from validated settings; DDL takes no bind parameters
    sql = TRACT_SQL.format(
        income=income,
        population=pop,
        min_pop=float(t.min_population),
        wh=float(t.weight_hvi),
        wc=float(t.weight_canopy),
        wi=float(t.weight_income),
    )
    with eng.begin() as con:
        for stmt in (s.strip() for s in sql.split(";")):
            if stmt:
                con.execute(text(stmt))
    df = pd.read_sql(
        "SELECT geoid, income, hvi, canopy_pct, priority, priority_order, ranked "
        "FROM results.tract_stats",
        eng,
    )
    for c in ("income", "hvi", "canopy_pct", "priority"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    r = df[df["ranked"].fillna(False).astype(bool)].copy()
    out = {"tracts": len(df), "ranked": len(r)}
    if len(r) > 2:
        out["rho_canopy_income"] = round(float(spearmanr(r["canopy_pct"], r["income"])[0]), 2)
        out["rho_priority_hvi"] = round(float(spearmanr(r["priority"], r["hvi"])[0]), 2)
        # top 20 by priority that sit in the highest HVI class (5, area-weighted >= 4.5)
        k = min(20, len(r))
        top = r.nlargest(k, "priority")
        out["top20_in_hvi5"] = int((top["hvi"] >= 4.5).sum())
        out["tracts_in_hvi5"] = int((r["hvi"] >= 4.5).sum())
    return out


# --- command -------------------------------------------------------------


def make_trees(
    cfg: Settings,
    limit: int | None = None,
    workers: int | None = None,
    restart: bool = False,
    stats_only: bool = False,
) -> dict:
    """Treetops and crowns per tile, then the street-tree check and tract tables."""
    from shapely.geometry import box
    from sqlalchemy import text

    from rooftree import db
    from rooftree.ingest import read_area

    t = cfg.trees
    eng = db.engine(cfg.db)
    chm = grid_dir(cfg) / "bronx_chm.tif"
    if not chm.exists():
        raise RuntimeError(f"{chm} missing; run `rooftree grid mosaic`")
    res: dict = {"tiles_now": 0, "failed": []}
    t0 = time.time()

    if not stats_only:
        if restart:
            reset(eng)
        area = read_area(eng, cfg.area.crs, 0).union_all()
        tiles = [
            g for g in grid_tiles(area.bounds, t.tile_size_m) if box(*g["bounds"]).intersects(area)
        ]
        done = done_tiles(eng)
        params = t.model_dump()
        jobs = [
            {**g, "chm": str(chm), "params": params} for g in tiles if g["tile_id"] not in done
        ]
        if limit:
            jobs = jobs[:limit]
        print(f"{len(tiles)} tiles; {len(jobs)} to do")
        ok = 0
        with ProcessPoolExecutor(max_workers=workers or t.workers) as pool:
            futs = {pool.submit(run_tile, j): j for j in jobs}
            for fut in as_completed(futs):
                j = futs[fut]
                try:
                    out = fut.result()
                except Exception as e:  # recorded with the error; retried on the next run
                    res["failed"].append(j["tile_id"])
                    with eng.begin() as con:
                        record_tile(con, j["tile_id"], 0, None, str(e)[:500])
                    print(f"failed {j['tile_id']}: {e}")
                    continue
                save_tile(eng, out, cfg.area.crs)
                ok += 1
                done_n = ok + len(res["failed"])
                left = (len(jobs) - done_n) * (time.time() - t0) / done_n
                print(
                    f"[{ok}/{len(jobs)}] {j['tile_id']}: {len(out['trees'])} trees, "
                    f"{out['seconds']} s  (about {left / 60:.0f} min left)"
                )
        res["tiles_now"] = ok

    with eng.connect() as con:
        n, h = con.execute(text("SELECT count(*), avg(height_m) FROM geom.treetops")).one()
    res["trees"] = n
    res["mean_height_m"] = round(float(h), 1) if h is not None else None
    print("street-tree check ...")
    res["detection"] = detection(eng, t.match_m, t.survey_date)
    print("canopy per tract ...")
    res["canopy"] = tract_canopy(cfg, eng)
    print("tract table ...")
    res["equity"] = tract_stats(cfg, eng)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    log_run(eng, "trees", {**t.model_dump(), **{k: v for k, v in res.items() if k != "failed"}})
    return res
