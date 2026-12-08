"""M3: roof faces per building from the DSM.

Roof cells = DSM cells inside the footprint (inset), above the height threshold and
without tree returns. Faces are found by repeated RANSAC plane fits (Open3D), split
into connected pieces, then refit by least squares for slope, aspect and fit error.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rooftree.config import Settings
from rooftree.grid import NODATA, grid_dir, log_run, tile_id

# --- plane geometry ------------------------------------------------------


def fit_plane(xyz: np.ndarray) -> tuple[float, float, float, float]:
    """Least-squares plane z = a*x + b*y + c; returns a, b, c (at the centroid) and RMSE."""
    x0, y0 = xyz[:, 0].mean(), xyz[:, 1].mean()
    A = np.column_stack([xyz[:, 0] - x0, xyz[:, 1] - y0, np.ones(len(xyz))])
    coef, *_ = np.linalg.lstsq(A, xyz[:, 2], rcond=None)
    res = xyz[:, 2] - A @ coef
    return float(coef[0]), float(coef[1]), float(coef[2]), float(np.sqrt(np.mean(res**2)))


def slope_aspect(a: float, b: float, flat_deg: float) -> tuple[float, float | None]:
    """Slope in degrees; aspect = downhill bearing clockwise from north, None when flat."""
    slope = math.degrees(math.atan(math.hypot(a, b)))
    if slope < flat_deg:
        return slope, None
    # downhill vector is (-a, -b) in (east, north)
    return slope, math.degrees(math.atan2(-a, -b)) % 360


# --- segmentation --------------------------------------------------------


def segment_roof(
    xyz: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    dist: float,
    iters: int,
    min_cells: int,
    max_faces: int,
    seed: int = 0,
) -> list[np.ndarray]:
    """Index arrays of roof faces: RANSAC plane, split into 8-connected pieces, repeat."""
    import open3d as o3d
    from scipy.ndimage import label

    o3d.utility.random.seed(seed)
    pts = xyz - xyz.mean(axis=0)
    remaining = np.arange(len(xyz))
    faces: list[np.ndarray] = []
    while len(remaining) >= min_cells and len(faces) < max_faces:
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[remaining]))
        _, inl = pc.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=iters)
        inl = remaining[np.asarray(inl, dtype=int)]
        if len(inl) < min_cells:
            break
        # coplanar cells in separate places become separate faces
        r, c = rows[inl], cols[inl]
        grid = np.zeros((r.max() - r.min() + 1, c.max() - c.min() + 1), dtype=bool)
        grid[r - r.min(), c - c.min()] = True
        lab, n = label(grid, structure=np.ones((3, 3), bool))
        part_of = lab[r - r.min(), c - c.min()]
        for k in range(1, n + 1):
            part = inl[part_of == k]
            if len(part) >= min_cells:
                faces.append(part)
        remaining = np.setdiff1d(remaining, inl, assume_unique=True)
    faces.sort(key=len, reverse=True)
    return faces[:max_faces]


def masks_of(parts: list[np.ndarray], rr, cc, shape) -> list[np.ndarray]:
    out = []
    for idx in parts:
        m = np.zeros(shape, dtype=bool)
        m[rr[idx], cc[idx]] = True
        out.append(m)
    return out


def is_wide(mask: np.ndarray, width_cells: int, min_core: int = 4) -> bool:
    """False for strips narrower than width_cells (parapets, roof edges)."""
    from scipy.ndimage import binary_erosion

    it = max(1, (width_cells - 1) // 2)
    core = binary_erosion(mask, structure=np.ones((3, 3), bool), iterations=it)
    return int(core.sum()) >= min_core


def merge_faces(
    parts: list[np.ndarray], xyz: np.ndarray, rr, cc, shape, max_rmse: float
) -> list[np.ndarray]:
    """Join touching faces when one plane fits both within max_rmse."""
    from scipy.ndimage import binary_dilation

    parts = list(parts)
    merged = True
    while merged and len(parts) > 1:
        merged = False
        masks = masks_of(parts, rr, cc, shape)
        grown = [binary_dilation(m, structure=np.ones((3, 3), bool)) for m in masks]
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                if not (grown[i] & masks[j]).any():
                    continue
                both = np.concatenate([parts[i], parts[j]])
                if fit_plane(xyz[both])[3] <= max_rmse:
                    parts[i] = both
                    del parts[j]
                    merged = True
                    break
            if merged:
                break
    parts.sort(key=len, reverse=True)
    return parts


def roof_cells(
    inside: np.ndarray,
    dsm: np.ndarray,
    height: np.ndarray,
    share: np.ndarray,
    min_height: float,
    max_share: float,
) -> np.ndarray:
    """Cells inside the inset footprint, high enough, and without tree returns."""
    with np.errstate(invalid="ignore"):
        ok = inside & np.isfinite(dsm) & (height >= min_height)
        # cells with no multi-return value count as roof
        ok &= ~(np.isfinite(share) & (share > max_share))
    return ok


def face_polygon(mask: np.ndarray, transform):
    """Union of the cells in mask as a MultiPolygon."""
    from rasterio.features import shapes
    from shapely.geometry import MultiPolygon, shape
    from shapely.ops import unary_union

    polys = [shape(g) for g, v in shapes(mask.astype("uint8"), mask=mask, transform=transform)]
    geom = unary_union(polys)
    return geom if geom.geom_type == "MultiPolygon" else MultiPolygon([geom])


# --- worker --------------------------------------------------------------


def _read(src, window):
    a = src.read(1, window=window, boundless=True, fill_value=NODATA).astype("float64")
    return np.where(a == NODATA, np.nan, a)


def run_tile(job: dict) -> dict:
    """Worker process: roof faces for the buildings whose centroid lies in one tile."""
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window, from_bounds
    from shapely import wkb

    p = job["params"]
    t0 = time.time()
    geoms = [wkb.loads(b) for b in job["wkb"]]
    xs = [g.bounds for g in geoms]
    bounds = (
        min(b[0] for b in xs) - 1,
        min(b[1] for b in xs) - 1,
        max(b[2] for b in xs) + 1,
        max(b[3] for b in xs) + 1,
    )
    faces, buildings = [], []
    with (
        rasterio.open(job["dsm"]) as dsm_src,
        rasterio.open(job["ndsm"]) as ndsm_src,
        rasterio.open(job["multi"]) as share_src,
    ):
        win = from_bounds(*bounds, transform=dsm_src.transform).round_offsets().round_lengths()
        tr = dsm_src.window_transform(win)
        dsm, hgt = _read(dsm_src, win), _read(ndsm_src, win)
        # tile rasters share the DSM grid; same bounds, same window size
        swin = from_bounds(*bounds, transform=share_src.transform).round_offsets()
        share = _read(share_src, Window(swin.col_off, swin.row_off, win.width, win.height))
        res = abs(tr.a)
        min_cells = max(3, int(math.ceil(p["min_face_m2"] / res**2)))

        for bid, bin_, year, g in zip(job["bid"], job["bin"], job["year"], geoms, strict=True):
            row = {"bid": bid, "bin": bin_, "roof_cells": 0, "faces": 0}
            # not standing yet when the LiDAR was flown
            if year is not None and year > p["survey_year"]:
                buildings.append({**row, "status": "after_survey"})
                continue
            inset = g.buffer(-p["inset_m"])
            if inset.is_empty:
                buildings.append({**row, "status": "small"})
                continue
            # building sub-window inside the tile arrays
            c0, r1 = ~tr * (inset.bounds[0], inset.bounds[1])
            c1, r0 = ~tr * (inset.bounds[2], inset.bounds[3])
            r0, c0 = max(0, int(r0)), max(0, int(c0))
            r1, c1 = min(dsm.shape[0], int(r1) + 1), min(dsm.shape[1], int(c1) + 1)
            sub = (slice(r0, r1), slice(c0, c1))
            sub_tr = tr * tr.translation(c0, r0)
            shape_ = (r1 - r0, c1 - c0)
            if min(shape_) <= 0:
                buildings.append({**row, "status": "small"})
                continue
            inside = rasterize([inset], shape_, transform=sub_tr, dtype="uint8") == 1
            ok = roof_cells(
                inside, dsm[sub], hgt[sub], share[sub], p["min_height_m"], p["max_multi_share"]
            )
            n = int(ok.sum())
            row["roof_cells"] = n
            if n < min_cells:
                status = "no_roof" if inside.any() and n == 0 else "small"
                buildings.append({**row, "status": status})
                continue

            rr, cc = np.nonzero(ok)
            x, y = sub_tr * (cc + 0.5, rr + 0.5)
            xyz = np.column_stack([x, y, dsm[sub][rr, cc]])
            parts = segment_roof(
                xyz,
                rr,
                cc,
                dist=p["ransac_dist_m"],
                iters=p["ransac_iter"],
                min_cells=min_cells,
                max_faces=p["max_faces"],
            )
            parts = merge_faces(parts, xyz, rr, cc, shape_, p["merge_rmse_m"])
            width = int(round(p["min_width_m"] / res))
            masks = masks_of(parts, rr, cc, shape_)
            parts = [q for q, m in zip(parts, masks, strict=True) if is_wide(m, width)]
            for k, idx in enumerate(parts, start=1):
                a, b, c, rmse = fit_plane(xyz[idx])
                slope, aspect = slope_aspect(a, b, p["flat_deg"])
                m = np.zeros(shape_, dtype=bool)
                m[rr[idx], cc[idx]] = True
                area = len(idx) * res**2
                faces.append(
                    {
                        "bid": bid,
                        "face_id": k,
                        "bin": bin_,
                        "n_cells": len(idx),
                        "area_m2": area,
                        "surface_m2": area / math.cos(math.radians(slope)),
                        "slope_deg": round(slope, 2),
                        "aspect_deg": None if aspect is None else round(aspect, 1),
                        "height_m": float(np.nanmean(hgt[sub][rr[idx], cc[idx]])),
                        "elev_m": float(xyz[idx, 2].mean()),
                        "rmse_m": round(rmse, 3),
                        "wkb": face_polygon(m, sub_tr).wkb,
                    }
                )
            row["faces"] = len(parts)
            buildings.append({**row, "status": "faces" if parts else "no_plane"})
    return {
        "tile_id": job["tile_id"],
        "faces": faces,
        "buildings": buildings,
        "seconds": round(time.time() - t0, 1),
    }


# --- database ------------------------------------------------------------


def ensure_bid(eng) -> None:
    """Stable integer key on raw.buildings (dropped when the ingest step replaces it)."""
    from sqlalchemy import text

    with eng.begin() as con:
        con.execute(text("ALTER TABLE raw.buildings ADD COLUMN IF NOT EXISTS bid serial"))
        con.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS buildings_bid ON raw.buildings (bid)"))


def read_buildings(eng, crs: int, id_column: str, year_column: str):
    import geopandas as gpd
    from sqlalchemy import text

    with eng.connect() as con:
        cols = {
            r[0]
            for r in con.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'raw' AND table_name = 'buildings'"
                )
            )
        }
    bin_sql = f'"{id_column}"::text' if id_column in cols else "NULL::text"
    if id_column not in cols:
        print(f"raw.buildings has no column {id_column!r}; bin left empty")
    year_sql = f'"{year_column}"::integer' if year_column in cols else "NULL::integer"
    if year_column not in cols:
        print(f"raw.buildings has no column {year_column!r}; construction year not checked")
    q = f"SELECT bid, {bin_sql} AS bin, {year_sql} AS year, geom FROM raw.buildings ORDER BY bid"
    return gpd.read_postgis(q, eng, geom_col="geom").to_crs(crs)


def done_tiles(eng) -> set[str]:
    from sqlalchemy import text

    with eng.connect() as con:
        q = "SELECT tile_id FROM results.roof_tiles WHERE error IS NULL"
        return {r[0] for r in con.execute(text(q))}


def save_tile(eng, out: dict, bids: list[int], crs: int) -> None:
    """Replace faces and status rows of one tile's buildings in one transaction."""
    from sqlalchemy import text

    with eng.begin() as con:
        con.execute(text("DELETE FROM geom.roof_faces WHERE bid = ANY(:b)"), {"b": bids})
        if out["faces"]:
            con.execute(
                text(
                    "INSERT INTO geom.roof_faces (bid, face_id, bin, n_cells, area_m2, "
                    "surface_m2, slope_deg, aspect_deg, height_m, elev_m, rmse_m, geom) "
                    "VALUES (:bid, :face_id, :bin, :n_cells, :area_m2, :surface_m2, "
                    ":slope_deg, :aspect_deg, :height_m, :elev_m, :rmse_m, "
                    f"ST_Multi(ST_GeomFromWKB(:wkb, {int(crs)})))"
                ),
                out["faces"],
            )
        con.execute(
            text(
                "INSERT INTO results.roof_buildings (bid, bin, roof_cells, faces, status) "
                "VALUES (:bid, :bin, :roof_cells, :faces, :status) "
                "ON CONFLICT (bid) DO UPDATE SET bin = EXCLUDED.bin, "
                "roof_cells = EXCLUDED.roof_cells, faces = EXCLUDED.faces, "
                "status = EXCLUDED.status, done_at = now()"
            ),
            out["buildings"],
        )
        record_tile(con, out["tile_id"], len(bids), len(out["faces"]), out["seconds"], None)


def record_tile(con, tid, buildings, faces, seconds, error) -> None:
    from sqlalchemy import text

    con.execute(
        text(
            "INSERT INTO results.roof_tiles (tile_id, buildings, faces, seconds, error) "
            "VALUES (:t, :b, :f, :s, :e) ON CONFLICT (tile_id) DO UPDATE SET "
            "buildings = EXCLUDED.buildings, faces = EXCLUDED.faces, "
            "seconds = EXCLUDED.seconds, error = EXCLUDED.error, done_at = now()"
        ),
        {"t": tid, "b": buildings, "f": faces, "s": seconds, "e": error},
    )


def reset(eng) -> None:
    from sqlalchemy import text

    with eng.begin() as con:
        for t in ("geom.roof_faces", "results.roof_buildings", "results.roof_tiles"):
            con.execute(text(f"TRUNCATE {t}"))


def summary(eng) -> dict:
    from sqlalchemy import text

    with eng.connect() as con:
        rows = con.execute(text("SELECT status, count(*) FROM results.roof_buildings GROUP BY 1"))
        status = {r[0]: r[1] for r in rows}
        f = con.execute(
            text(
                "SELECT count(*), coalesce(sum(area_m2), 0), "
                "count(*) FILTER (WHERE aspect_deg IS NULL), "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY rmse_m) FROM geom.roof_faces"
            )
        ).one()
    return {
        "buildings": status,
        "faces": f[0],
        "roof_km2": round(f[1] / 1e6, 2),
        "flat_pct": round(100 * f[2] / f[0], 1) if f[0] else 0.0,
        "median_rmse_m": round(f[3], 3) if f[3] is not None else None,
    }


# --- command -------------------------------------------------------------


def _multi_vrt(cfg: Settings) -> Path:
    """VRT over the per-tile multi-return rasters from `grid tiles`."""
    from osgeo import gdal

    from rooftree.grid import _vrt

    gdal.UseExceptions()
    tiles_dir = grid_dir(cfg) / "tiles"
    files = sorted(str(p) for p in tiles_dir.glob("*_multi.tif"))
    if not files:
        raise RuntimeError(f"no multi-return rasters in {tiles_dir}; run `rooftree grid tiles`")
    work = grid_dir(cfg) / "work"
    work.mkdir(parents=True, exist_ok=True)
    return _vrt(work / "roof_multi.vrt", files)


def make_roofs(
    cfg: Settings,
    limit: int | None = None,
    workers: int | None = None,
    restart: bool = False,
) -> dict:
    """Roof faces for every building; skips finished tiles unless restart."""
    import pandas as pd

    from rooftree import db

    r = cfg.roofs
    eng = db.engine(cfg.db)
    gdir = grid_dir(cfg)
    dsm, ndsm_ = gdir / "bronx_dsm.tif", gdir / "bronx_ndsm.tif"
    for f in (dsm, ndsm_):
        if not f.exists():
            raise RuntimeError(f"{f} missing; run `rooftree grid mosaic`")
    multi = _multi_vrt(cfg)

    if restart:
        reset(eng)
    ensure_bid(eng)
    bld = read_buildings(eng, cfg.area.crs, r.id_column, r.year_column)
    cent = bld.geometry.representative_point()
    size = r.tile_size_m
    bld["tile_id"] = [
        tile_id(x // size * size, y // size * size) for x, y in zip(cent.x, cent.y, strict=True)
    ]
    done = done_tiles(eng)
    params = r.model_dump()
    jobs = []
    for tid, grp in bld.groupby("tile_id", sort=True):
        if tid in done:
            continue
        jobs.append(
            {
                "tile_id": tid,
                "bid": [int(b) for b in grp["bid"]],
                "bin": [None if v is None else str(v) for v in grp["bin"]],
                "year": [None if pd.isna(v) else int(v) for v in grp["year"]],
                "wkb": [g.wkb for g in grp.geometry],
                "dsm": str(dsm),
                "ndsm": str(ndsm_),
                "multi": str(multi),
                "params": params,
            }
        )
    total = len(jobs) + len(done)
    if limit:
        jobs = jobs[:limit]
    workers = workers or r.workers
    n_bld = sum(len(j["bid"]) for j in jobs)
    print(f"{len(bld):,} buildings in {total} tiles; {len(jobs)} tiles ({n_bld:,} buildings) to do")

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
                    record_tile(con, j["tile_id"], len(j["bid"]), 0, None, str(e)[:500])
                print(f"failed {j['tile_id']}: {e}")
                continue
            save_tile(eng, out, j["bid"], cfg.area.crs)
            ok += 1
            done_n = ok + len(failed)
            left = (len(jobs) - done_n) * (time.time() - t0) / done_n
            print(
                f"[{ok}/{len(jobs)}] {j['tile_id']}: {len(j['bid'])} buildings, "
                f"{len(out['faces'])} faces, {out['seconds']} s  (about {left / 60:.0f} min left)"
            )
    s = summary(eng)
    s.update({"tiles_now": ok, "failed": failed, "minutes": round((time.time() - t0) / 60, 1)})
    log_run(eng, "roofs", {**params, **{k: v for k, v in s.items() if k != "failed"}})
    return s
