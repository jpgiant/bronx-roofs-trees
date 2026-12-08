"""M4: annual solar energy per roof face, with and without tree shade.

Each face is sampled on a regular grid. For every sample point a horizon profile
(highest obstacle angle per direction) is traced over two surfaces: the DSM, and the
DSM with canopy cells set to ground. Hourly TMY sun positions are compared against
both profiles; the sky view above the horizon scales diffuse light.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from rooftree.config import Settings
from rooftree.grid import NODATA, grid_dir, log_run, tile_id

# --- horizon -------------------------------------------------------------


def ray_steps(max_dist: float, cell: float) -> np.ndarray:
    """Distances along each ray: dense near the point, sparser far away."""
    d = np.concatenate(
        [np.arange(cell, 20, cell), np.arange(20, 60, 2.0), np.arange(60, max_dist + 1e-6, 5.0)]
    )
    return np.unique(d[d <= max_dist]).astype("float32")


def pool_max(a: np.ndarray, k: int) -> np.ndarray:
    """Block maximum over k x k cells; NaN counts as no obstacle (-inf)."""
    a = np.where(np.isnan(a), -np.inf, a).astype("float32")
    if k <= 1:
        return a
    h, w = a.shape
    H, W = -(-h // k) * k, -(-w // k) * k
    p = np.full((H, W), -np.inf, dtype="float32")
    p[:h, :w] = a
    return p.reshape(H // k, k, W // k, k).max(axis=(1, 3))


def plane_rise(slope_deg, aspect_deg, theta_deg) -> np.ndarray:
    """Rise of the face's own plane per metre along each bearing; 0 for flat faces."""
    s = np.tan(np.radians(np.nan_to_num(np.asarray(slope_deg, dtype="float64"))))
    asp = np.asarray(aspect_deg, dtype="float64")
    flat = np.isnan(asp)
    # aspect is the downhill bearing, so the plane rises towards aspect + 180
    r = -s[..., None] * np.cos(np.radians(theta_deg[None, :] - np.nan_to_num(asp)[..., None]))
    r[flat] = 0.0
    return r


def horizons(
    surf: np.ndarray,
    tr,
    xs: np.ndarray,
    ys: np.ndarray,
    z0: np.ndarray,
    rise: np.ndarray,
    steps: np.ndarray,
    n_dir: int,
    chunk: int = 512,
) -> np.ndarray:
    """Horizon angle (degrees, >= 0) per point and direction.

    surf: obstacle heights on the grid of transform tr (-inf = none).
    rise: (P, n_dir) own-plane rise per metre; cells at or below the plane are skipped.
    """
    theta = np.radians(np.arange(n_dir) * 360.0 / n_dir)
    dx, dy = np.sin(theta).astype("float32"), np.cos(theta).astype("float32")
    H, W = surf.shape
    out = np.zeros((len(xs), n_dir), dtype="float32")
    for i in range(0, len(xs), chunk):
        sl = slice(i, i + chunk)
        X = xs[sl, None, None] + dx[None, :, None] * steps[None, None, :]
        Y = ys[sl, None, None] + dy[None, :, None] * steps[None, None, :]
        col = np.floor((X - tr.c) / tr.a).astype(np.int64)
        row = np.floor((Y - tr.f) / tr.e).astype(np.int64)
        ok = (row >= 0) & (row < H) & (col >= 0) & (col < W)
        Z = np.full(X.shape, -np.inf, dtype="float32")
        Z[ok] = surf[row[ok], col[ok]]
        z = z0[sl, None, None]
        own = z + rise[sl, :, None] * steps[None, None, :]
        with np.errstate(invalid="ignore"):
            tan = np.where(Z > own, (Z - z) / steps[None, None, :], -np.inf)
        out[sl] = np.degrees(np.arctan(np.maximum(tan.max(axis=2), 0.0)))
    return out


def sky_visible(h: np.ndarray, hp: np.ndarray) -> np.ndarray:
    """Share of the sky above the face's own plane that obstacles leave open (0-1)."""
    c = np.cos(np.radians(np.maximum(h, hp))) ** 2
    c0 = np.cos(np.radians(hp)) ** 2
    return np.clip(c.sum(axis=1) / c0.sum(axis=1), 0.0, 1.0)


# --- energy --------------------------------------------------------------


def face_light(
    slope_deg: float, aspect_deg: float | None, sun: dict, albedo: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Hourly beam and sky diffuse on the face (W/m2, unshaded) and annual ground part (Wh/m2)."""
    beta = 0.0 if aspect_deg is None else math.radians(slope_deg)
    az_face = math.radians(180.0 if aspect_deg is None else aspect_deg)
    zen = np.radians(sun["zenith"])
    cos_aoi = np.cos(zen) * math.cos(beta) + np.sin(zen) * math.sin(beta) * np.cos(
        np.radians(sun["azimuth"]) - az_face
    )
    beam = sun["dni"] * np.clip(cos_aoi, 0.0, None)
    sky = sun["dhi"] * (1 + math.cos(beta)) / 2
    ground = float((sun["ghi"] * albedo * (1 - math.cos(beta)) / 2).sum())
    return beam, sky, ground


def point_energy(
    h_all: np.ndarray,
    h_bld: np.ndarray,
    hp: np.ndarray,
    beam: np.ndarray,
    sky: np.ndarray,
    ground: float,
    sun: dict,
    n_dir: int,
    chunk: int = 256,
) -> dict:
    """Annual Wh/m2 per point: open sky, buildings only, buildings and trees."""
    idx = np.rint(sun["azimuth"] / (360.0 / n_dir)).astype(int) % n_dir
    elev, op = sun["elevation"], sun["tree_block"]
    P = len(h_all)
    b_with, b_bld = np.empty(P), np.empty(P)
    for i in range(0, P, chunk):
        sl = slice(i, i + chunk)
        bb = elev[None, :] < h_bld[sl][:, idx]
        ba = elev[None, :] < h_all[sl][:, idx]
        f = np.where(bb, 0.0, np.where(ba, 1.0 - op[None, :], 1.0))
        b_with[sl] = f @ beam
        b_bld[sl] = (~bb) @ beam
    v_all, v_bld = sky_visible(h_all, hp), sky_visible(h_bld, hp)
    sky_sum, sky_tree = float(sky.sum()), float((sky * op).sum())
    # trees block diffuse light in proportion to how much they block the sun that hour
    d_bld = v_bld * sky_sum
    d_with = d_bld - (v_bld - v_all) * sky_tree
    return {
        "open": float(beam.sum()) + sky_sum + ground,
        "bld": b_bld + d_bld + ground,
        "with": b_with + d_with + ground,
        "svf": v_all,
        "svf_bld": v_bld,
    }


def usable(slope: float, aspect: float | None, area_m2: float, p: dict) -> bool:
    if slope > p["max_slope_deg"] or area_m2 < p["min_area_m2"]:
        return False
    if aspect is None:
        return True
    return abs((aspect - 180.0 + 180.0) % 360.0 - 180.0) <= p["max_off_south_deg"]


def usable_area(slope: float, aspect: float | None, area_m2: float, surface_m2: float, p) -> float:
    # flat roofs need gaps between panel rows and setbacks; sloped roofs take flush panels
    if aspect is None:
        return area_m2 * p["fill_flat"]
    return surface_m2 * p["fill_sloped"]


# --- sampling ------------------------------------------------------------


def sample_points(geom, spacing: float) -> np.ndarray:
    """Cell centres of a spacing grid inside geom; the representative point if none."""
    from shapely import contains_xy

    x0, y0, x1, y1 = geom.bounds
    xs = np.arange(math.floor(x0 / spacing) * spacing + spacing / 2, x1, spacing)
    ys = np.arange(math.floor(y0 / spacing) * spacing + spacing / 2, y1, spacing)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    inside = contains_xy(geom, gx, gy)
    if not inside.any():
        p = geom.representative_point()
        return np.array([[p.x, p.y]])
    return np.column_stack([gx[inside], gy[inside]])


# --- worker --------------------------------------------------------------


def _read(src, window):
    a = src.read(1, window=window, boundless=True, fill_value=NODATA).astype("float32")
    return np.where(a == NODATA, np.nan, a)


def run_tile(job: dict) -> dict:
    """Worker process: solar values for the faces of one tile."""
    import rasterio
    from rasterio.windows import from_bounds
    from shapely import wkb

    p = job["params"]
    sun = job["sun"]
    t0 = time.time()
    geoms = [wkb.loads(b) for b in job["wkb"]]
    m = p["max_dist_m"] + 2
    bx = [g.bounds for g in geoms]
    bounds = (
        min(b[0] for b in bx) - m,
        min(b[1] for b in bx) - m,
        max(b[2] for b in bx) + m,
        max(b[3] for b in bx) + m,
    )
    with (
        rasterio.open(job["dsm"]) as dsm_src,
        rasterio.open(job["dtm"]) as dtm_src,
        rasterio.open(job["chm"]) as chm_src,
    ):
        win = from_bounds(*bounds, transform=dsm_src.transform).round_offsets().round_lengths()
        tr = dsm_src.window_transform(win)
        dsm, dtm, chm = _read(dsm_src, win), _read(dtm_src, win), _read(chm_src, win)
    res = abs(tr.a)
    # surface without trees: canopy cells take the ground height
    with np.errstate(invalid="ignore"):
        no_trees = np.where(chm > 0, dtm, dsm)
    k = max(1, int(round(p["horizon_cell_m"] / res)))
    s_all, s_bld = pool_max(dsm, k), pool_max(no_trees, k)
    tr_k = tr * tr.scale(k)
    steps = ray_steps(p["max_dist_m"], p["horizon_cell_m"])
    n_dir = p["directions"]
    theta = np.arange(n_dir) * 360.0 / n_dir

    rows = []
    for bid, fid, slope, aspect, area, surface, g in zip(
        job["bid"],
        job["face_id"],
        job["slope"],
        job["aspect"],
        job["area"],
        job["surface"],
        geoms,
        strict=True,
    ):
        pts = sample_points(g, p["sample_m"])
        c = np.floor((pts[:, 0] - tr.c) / tr.a).astype(int)
        r = np.floor((pts[:, 1] - tr.f) / tr.e).astype(int)
        r = np.clip(r, 0, dsm.shape[0] - 1)
        c = np.clip(c, 0, dsm.shape[1] - 1)
        z = dsm[r, c]
        keep = np.isfinite(z)
        if not keep.any():
            continue
        pts, z = pts[keep], z[keep] + p["point_offset_m"]
        xs, ys = pts[:, 0].astype("float32"), pts[:, 1].astype("float32")
        asp = np.nan if aspect is None else aspect
        rise = plane_rise(np.full(len(xs), slope), np.full(len(xs), asp), theta).astype("float32")
        h_all = horizons(s_all, tr_k, xs, ys, z.astype("float32"), rise, steps, n_dir)
        h_bld = horizons(s_bld, tr_k, xs, ys, z.astype("float32"), rise, steps, n_dir)
        hp = np.degrees(np.arctan(np.maximum(rise, 0.0)))
        beam, sky, ground = face_light(slope, aspect, sun, p["albedo"])
        e = point_energy(h_all, h_bld, hp, beam, sky, ground, sun, n_dir)

        kwh_m2 = float(e["with"].mean()) / 1000
        kwh_bld = float(e["bld"].mean()) / 1000
        kwh_open = e["open"] / 1000
        ok = usable(slope, aspect, area, p)
        u_m2 = usable_area(slope, aspect, area, surface, p) if ok else 0.0
        yield_ = p["efficiency"] * (1 - p["system_loss"])
        rows.append(
            {
                "bid": bid,
                "face_id": fid,
                "tile_id": job["tile_id"],
                "n_points": int(len(xs)),
                "svf": round(float(e["svf"].mean()), 3),
                "svf_no_trees": round(float(e["svf_bld"].mean()), 3),
                "open_kwh_m2": round(kwh_open, 1),
                "no_trees_kwh_m2": round(kwh_bld, 1),
                "kwh_m2": round(kwh_m2, 1),
                "tree_loss_pct": round(100 * (1 - kwh_m2 / kwh_bld), 2) if kwh_bld > 0 else 0.0,
                "building_loss_pct": round(100 * (1 - kwh_bld / kwh_open), 2)
                if kwh_open > 0
                else 0.0,
                "usable": ok,
                "usable_m2": round(u_m2, 1),
                "kwh_year": round(kwh_m2 * u_m2 * yield_, 1),
                "kwh_year_no_trees": round(kwh_bld * u_m2 * yield_, 1),
            }
        )
    return {"tile_id": job["tile_id"], "rows": rows, "seconds": round(time.time() - t0, 1)}


# --- sun -----------------------------------------------------------------


def load_sun(cfg: Settings, lat: float, lon: float) -> dict:
    """Daylight hours of the TMY file with sun position and tree blocking share."""
    import pandas as pd
    import pvlib

    path = cfg.paths.raw / "tmy_pvgis.csv"
    if not path.exists():
        raise RuntimeError(f"{path} missing; run `rooftree ingest --only weather`")
    tmy = pd.read_csv(path, index_col=0)
    tmy.index = pd.to_datetime(tmy.index, utc=True)
    pos = pvlib.solarposition.get_solarposition(tmy.index, lat, lon)
    s = cfg.solar
    day = (pos["apparent_elevation"] > 0) & ((tmy["dni"] + tmy["dhi"]) > 0)
    months = tmy.index.month
    leaf_on = np.isin(months, s.leaf_on_months)
    block = np.where(leaf_on, s.tree_block_leaf_on, s.tree_block_leaf_off)
    return {
        "elevation": pos["apparent_elevation"][day].to_numpy("float32"),
        "zenith": pos["apparent_zenith"][day].to_numpy("float64"),
        "azimuth": pos["azimuth"][day].to_numpy("float64"),
        "dni": tmy["dni"][day].to_numpy("float64"),
        "dhi": tmy["dhi"][day].to_numpy("float64"),
        "ghi": tmy["ghi"][day].to_numpy("float64"),
        "tree_block": block[day.to_numpy()].astype("float64"),
        "ghi_year_kwh_m2": float(tmy["ghi"].sum()) / 1000,
    }


# --- database ------------------------------------------------------------


def read_faces(eng, crs: int):
    import geopandas as gpd

    q = (
        "SELECT bid, face_id, slope_deg, aspect_deg, area_m2, surface_m2, geom "
        "FROM geom.roof_faces ORDER BY bid, face_id"
    )
    return gpd.read_postgis(q, eng, geom_col="geom").to_crs(crs)


def done_tiles(eng) -> set[str]:
    from sqlalchemy import text

    with eng.connect() as con:
        q = "SELECT tile_id FROM results.solar_tiles WHERE error IS NULL"
        return {r[0] for r in con.execute(text(q))}


COLS = (
    "bid, face_id, tile_id, n_points, svf, svf_no_trees, open_kwh_m2, no_trees_kwh_m2, "
    "kwh_m2, tree_loss_pct, building_loss_pct, usable, usable_m2, kwh_year, kwh_year_no_trees"
)


def save_tile(eng, out: dict, n_faces: int) -> None:
    from sqlalchemy import text

    with eng.begin() as con:
        q = "DELETE FROM results.roof_solar WHERE tile_id = :t"
        con.execute(text(q), {"t": out["tile_id"]})
        if out["rows"]:
            vals = ", ".join(":" + c.strip() for c in COLS.split(","))
            q = f"INSERT INTO results.roof_solar ({COLS}) VALUES ({vals})"
            con.execute(text(q), out["rows"])
        record_tile(con, out["tile_id"], n_faces, out["seconds"], None)


def record_tile(con, tid, faces, seconds, error) -> None:
    from sqlalchemy import text

    con.execute(
        text(
            "INSERT INTO results.solar_tiles (tile_id, faces, seconds, error) "
            "VALUES (:t, :f, :s, :e) ON CONFLICT (tile_id) DO UPDATE SET "
            "faces = EXCLUDED.faces, seconds = EXCLUDED.seconds, "
            "error = EXCLUDED.error, done_at = now()"
        ),
        {"t": tid, "f": faces, "s": seconds, "e": error},
    )


def reset(eng) -> None:
    from sqlalchemy import text

    with eng.begin() as con:
        for t in ("results.roof_solar", "results.solar_tiles"):
            con.execute(text(f"TRUNCATE {t}"))


def summary(eng) -> dict:
    from sqlalchemy import text

    with eng.connect() as con:
        f = con.execute(
            text(
                "SELECT count(*), count(*) FILTER (WHERE usable), "
                "coalesce(sum(usable_m2), 0), coalesce(sum(kwh_year), 0), "
                "coalesce(sum(kwh_year_no_trees), 0), "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY kwh_m2) FILTER (WHERE usable), "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY open_kwh_m2) "
                "FROM results.roof_solar"
            )
        ).one()
        shaded = con.execute(
            text("SELECT count(*) FROM results.roof_solar WHERE usable AND tree_loss_pct >= 10")
        ).scalar()
    with_t, without = float(f[3]), float(f[4])
    return {
        "faces": f[0],
        "usable_faces": f[1],
        "usable_km2": round(float(f[2]) / 1e6, 2),
        "gwh_year": round(with_t / 1e6, 1),
        "gwh_year_no_trees": round(without / 1e6, 1),
        "tree_loss_pct": round(100 * (1 - with_t / without), 2) if without else 0.0,
        "median_kwh_m2": round(f[5], 0) if f[5] is not None else None,
        "median_open_kwh_m2": round(f[6], 0) if f[6] is not None else None,
        "faces_tree_loss_10pct": shaded,
    }


# --- command -------------------------------------------------------------


def make_solar(
    cfg: Settings,
    limit: int | None = None,
    workers: int | None = None,
    restart: bool = False,
) -> dict:
    """Solar values for every roof face; skips finished tiles unless restart."""
    import pandas as pd

    from rooftree import db
    from rooftree.ingest import read_area

    s = cfg.solar
    eng = db.engine(cfg.db)
    gdir = grid_dir(cfg)
    rasters = {k: gdir / f"bronx_{k}.tif" for k in ("dsm", "dtm", "chm")}
    for f in rasters.values():
        if not f.exists():
            raise RuntimeError(f"{f} missing; run `rooftree grid mosaic`")

    c = read_area(eng, cfg.area.crs, 0).to_crs(4326).union_all().centroid
    sun = load_sun(cfg, c.y, c.x)
    print(
        f"TMY: {len(sun['dni']):,} daylight hours, GHI {sun['ghi_year_kwh_m2']:.0f} kWh/m2/yr"
    )

    if restart:
        reset(eng)
    faces = read_faces(eng, cfg.area.crs)
    if faces.empty:
        raise RuntimeError("geom.roof_faces is empty; run `rooftree roofs`")
    cent = faces.geometry.representative_point()
    size = s.tile_size_m
    faces["tile_id"] = [
        tile_id(x // size * size, y // size * size) for x, y in zip(cent.x, cent.y, strict=True)
    ]
    done = done_tiles(eng)
    params = s.model_dump()
    jobs = []
    for tid, grp in faces.groupby("tile_id", sort=True):
        if tid in done:
            continue
        jobs.append(
            {
                "tile_id": tid,
                "bid": [int(v) for v in grp["bid"]],
                "face_id": [int(v) for v in grp["face_id"]],
                "slope": [float(v) for v in grp["slope_deg"]],
                "aspect": [None if pd.isna(v) else float(v) for v in grp["aspect_deg"]],
                "area": [float(v) for v in grp["area_m2"]],
                "surface": [float(v) for v in grp["surface_m2"]],
                "wkb": [g.wkb for g in grp.geometry],
                **{k: str(v) for k, v in rasters.items()},
                "sun": sun,
                "params": params,
            }
        )
    total = len(jobs) + len(done)
    if limit:
        jobs = jobs[:limit]
    workers = workers or s.workers
    n_faces = sum(len(j["bid"]) for j in jobs)
    print(f"{len(faces):,} faces in {total} tiles; {len(jobs)} tiles ({n_faces:,} faces) to do")

    ok, failed, t0 = 0, [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_tile, j): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                out = fut.result()
            except Exception as e:  # recorded with the error; retried on the next run
                failed.append(j["tile_id"])
                with eng.begin() as con:
                    record_tile(con, j["tile_id"], len(j["bid"]), None, str(e)[:500])
                print(f"failed {j['tile_id']}: {e}")
                continue
            save_tile(eng, out, len(j["bid"]))
            ok += 1
            done_n = ok + len(failed)
            left = (len(jobs) - done_n) * (time.time() - t0) / done_n
            print(
                f"[{ok}/{len(jobs)}] {j['tile_id']}: {len(j['bid'])} faces, "
                f"{out['seconds']} s  (about {left / 60:.0f} min left)"
            )
    res = summary(eng)
    res.update(
        {
            "ghi_year_kwh_m2": round(sun["ghi_year_kwh_m2"], 0),
            "tiles_now": ok,
            "failed": failed,
            "minutes": round((time.time() - t0) / 60, 1),
        }
    )
    log_run(eng, "solar", {**params, **{k: v for k, v in res.items() if k != "failed"}})
    return res
