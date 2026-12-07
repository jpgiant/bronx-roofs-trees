"""M2: DTM, DSM, nDSM and CHM rasters from the LiDAR tiles.

Pass 1 (`tiles`): per 6538 grid tile, read the COPC files that overlap it, reproject,
drop noise and water, and rasterise ground (IDW), surface (max) and multi-return share.
Pass 2 (`mosaic`): fill DTM/DSM gaps over the whole area, then derive nDSM and CHM
block by block and write COGs.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rooftree.config import Settings

NODATA = -9999.0
# 1 unclassified, 2 ground, 10 ignored ground (near breaklines), 17 bridge deck
KEEP_CLASSES = (1, 2, 10, 17)
LAYERS = ("dtm", "dsm", "ndsm", "chm")


# --- grid ----------------------------------------------------------------


def tile_id(xmin: float, ymin: float) -> str:
    return f"e{int(xmin):07d}_n{int(ymin):07d}"


def grid_tiles(bounds: tuple[float, float, float, float], size: float) -> list[dict]:
    """Square tiles of `size` covering bounds, snapped to multiples of `size`."""
    x0 = math.floor(bounds[0] / size) * size
    y0 = math.floor(bounds[1] / size) * size
    x1 = math.ceil(bounds[2] / size) * size
    y1 = math.ceil(bounds[3] / size) * size
    out = []
    for y in np.arange(y0, y1, size):
        for x in np.arange(x0, x1, size):
            out.append({"tile_id": tile_id(x, y), "bounds": (x, y, x + size, y + size)})
    return out


def bounds_str(b: tuple[float, float, float, float], srs: str | None = None) -> str:
    """PDAL bounds string; optional SRS suffix for readers.copc."""
    s = f"([{b[0]}, {b[2]}], [{b[1]}, {b[3]}])"
    return f"{s}/{srs}" if srs else s


def buffered(b: tuple[float, float, float, float], m: float) -> tuple[float, ...]:
    return (b[0] - m, b[1] - m, b[2] + m, b[3] + m)


# --- source CRS ----------------------------------------------------------


def source_srs(path: Path) -> dict:
    """CRS from a LAS/COPC header: WKT, name, horizontal and vertical EPSG codes."""
    import laspy

    with laspy.open(path) as f:
        crs = f.header.parse_crs()
    if crs is None:
        raise RuntimeError(f"{path.name} has no CRS in its header")
    parts = crs.sub_crs_list if crs.is_compound else [crs]
    vertical = next((c for c in parts if c.is_vertical), None)
    return {
        "wkt": crs.to_wkt(),
        "name": crs.name,
        "horizontal": parts[0].to_epsg(),
        "vertical": vertical.to_epsg() if vertical else None,
    }


def reprojection_srs(crs: int, src: dict) -> tuple[str, str]:
    """in_srs/out_srs for filters.reprojection.

    Horizontal-only (2D to 2D) when the source has an EPSG code: Z passes through
    unchanged and stays in the source vertical datum, with no vertical grid lookups.
    """
    if src["horizontal"]:
        return f"EPSG:{src['horizontal']}", f"EPSG:{crs}"
    out = f"EPSG:{crs}+{src['vertical']}" if src["vertical"] else f"EPSG:{crs}"
    return src["wkt"], out


# --- pass 1: per-tile rasters --------------------------------------------


def tile_pipeline(
    files: list[str],
    core: tuple[float, ...],
    read: tuple[float, ...],
    out: dict[str, str],
    *,
    crs: int,
    in_srs: str,
    out_srs: str,
    resolution: float,
    outlier_k: int,
    outlier_mult: float,
) -> list[dict]:
    """PDAL stages for one grid tile: three GeoTIFFs (ground IDW, max + count, multi share)."""
    stages: list[dict] = []
    for i, f in enumerate(files):
        stages.append(
            {
                "type": "readers.copc",
                "filename": f,
                "bounds": bounds_str(read, f"EPSG:{crs}"),
                "tag": f"r{i}",
            }
        )
    stages.append({"type": "filters.merge", "inputs": [f"r{i}" for i in range(len(files))]})
    # class filter first: water and noise never reach the slower stages
    stages.append(
        {
            "type": "filters.range",
            "limits": ",".join(f"Classification[{c}:{c}]" for c in KEEP_CLASSES),
        }
    )
    stages.append({"type": "filters.reprojection", "in_srs": in_srs, "out_srs": out_srs})
    if outlier_k:
        # isolated points (birds, multipath) -> class 7, then dropped
        stages += [
            {
                "type": "filters.outlier",
                "method": "statistical",
                "mean_k": outlier_k,
                "multiplier": outlier_mult,
            },
            {"type": "filters.range", "limits": "Classification![7:7]"},
        ]
    stages += [
        # 1 where the pulse had more than one return (vegetation, edges), else 0
        {"type": "filters.ferry", "dimensions": "=>Multi"},
        {"type": "filters.assign", "value": "Multi = 1 WHERE NumberOfReturns > 1"},
    ]
    gdal_common = {
        "type": "writers.gdal",
        "resolution": resolution,
        "bounds": bounds_str(core),
        "nodata": NODATA,
        "data_type": "float32",
        "override_srs": f"EPSG:{crs}",
        "gdalopts": "TILED=YES,COMPRESS=DEFLATE",
    }
    # linear chain: a branched pipeline executed only one of its writers;
    # each writer passes its points on to the next stage
    stages += [
        {**gdal_common, "filename": out["surface"], "output_type": "max,count"},
        {**gdal_common, "filename": out["multi"], "dimension": "Multi", "output_type": "mean"},
        {"type": "filters.range", "limits": "Classification[2:2]"},
        {**gdal_common, "filename": out["ground"], "output_type": "idw"},
    ]
    return stages


def tile_outputs(tiles_dir: Path, tid: str) -> dict[str, str]:
    return {k: str(tiles_dir / f"{tid}_{k}.tif") for k in ("ground", "surface", "multi")}


def run_tile(job: dict) -> dict:
    """Worker process: run one tile pipeline; returns timing and ground point count."""
    import pdal

    t0 = time.time()
    p = pdal.Pipeline(json.dumps(job["pipeline"]))
    n = p.execute()
    return {"tile_id": job["tile_id"], "points": int(n), "seconds": round(time.time() - t0, 1)}


# --- pass 2: rules on arrays ---------------------------------------------


def ndsm(dsm: np.ndarray, dtm: np.ndarray) -> np.ndarray:
    """Height above ground, negatives clipped to 0; NaN where either input is NaN."""
    return np.clip(dsm - dtm, 0, None)


def canopy_mask(
    height: np.ndarray,
    multi_share: np.ndarray,
    building: np.ndarray,
    min_height: float,
    min_share: float,
) -> np.ndarray:
    """Tall, multi-return cells outside building footprints."""
    with np.errstate(invalid="ignore"):
        return (height >= min_height) & (multi_share >= min_share) & ~building


def despike(dsm: np.ndarray, max_m: float) -> np.ndarray:
    """Replace cells more than max_m above their 3x3 median (birds, wires, stray returns)."""
    if max_m <= 0:
        return dsm
    from scipy.ndimage import median_filter

    filled = np.where(np.isnan(dsm), -1e9, dsm)
    med = median_filter(filled, size=3, mode="nearest")
    with np.errstate(invalid="ignore"):
        # median from empty neighbours (-1e9) never counts
        spike = ((dsm - med) > max_m) & (med > -1e8)
    return np.where(spike, med, dsm).astype(dsm.dtype)


def smooth_share(share: np.ndarray, size: int = 3) -> np.ndarray:
    """Mean multi-return share over a size x size window, ignoring empty cells."""
    from scipy.ndimage import uniform_filter

    valid = np.isfinite(share)
    num = uniform_filter(np.where(valid, share, 0.0), size, mode="nearest")
    den = uniform_filter(valid.astype("float64"), size, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


# --- database ------------------------------------------------------------


def done_tiles(eng) -> set[str]:
    from sqlalchemy import text

    with eng.connect() as con:
        q = "SELECT tile_id FROM results.grid_tiles WHERE error IS NULL"
        return {r[0] for r in con.execute(text(q))}


def record_tile(eng, row: dict, crs: int) -> None:
    from sqlalchemy import text

    b = row["bounds"]
    with eng.begin() as con:
        con.execute(
            text(
                "INSERT INTO results.grid_tiles (tile_id, files, points, seconds, error, geom) "
                "VALUES (:tile_id, :files, :points, :seconds, :error, "
                "ST_MakeEnvelope(:x0, :y0, :x1, :y1, :crs)) "
                "ON CONFLICT (tile_id) DO UPDATE SET files = EXCLUDED.files, "
                "points = EXCLUDED.points, seconds = EXCLUDED.seconds, "
                "error = EXCLUDED.error, done_at = now()"
            ),
            {
                "tile_id": row["tile_id"],
                "files": row.get("files"),
                "points": row.get("points"),
                "seconds": row.get("seconds"),
                "error": row.get("error"),
                "x0": b[0],
                "y0": b[1],
                "x1": b[2],
                "y1": b[3],
                "crs": crs,
            },
        )


def log_run(eng, step: str, params: dict) -> None:
    from sqlalchemy import text

    with eng.begin() as con:
        con.execute(
            text("INSERT INTO results.run (step, params) VALUES (:s, CAST(:p AS jsonb))"),
            {"s": step, "p": json.dumps(params)},
        )


# --- commands ------------------------------------------------------------


def grid_dir(cfg: Settings) -> Path:
    return cfg.paths.data / "grid"


def make_tiles(cfg: Settings, limit: int | None = None, workers: int | None = None) -> dict:
    """Pass 1: per-tile ground, surface and multi-return rasters; skips finished tiles."""
    import geopandas as gpd
    from shapely.geometry import box

    from rooftree import db
    from rooftree.ingest import read_area

    g = cfg.grid
    eng = db.engine(cfg.db)
    area = read_area(eng, cfg.area.crs, cfg.area.buffer_m)
    poly = area.union_all()
    index = gpd.read_postgis(
        "SELECT filename, geom FROM raw.lidar_index", eng, geom_col="geom"
    ).to_crs(cfg.area.crs)
    lazdir = cfg.paths.laz
    index = index[index["filename"].map(lambda f: (lazdir / f).exists())]
    if index.empty:
        raise RuntimeError(f"no LiDAR files in {lazdir}; run `rooftree lidar`")

    src = source_srs(lazdir / index["filename"].iloc[0])
    in_srs, out_srs = reprojection_srs(cfg.area.crs, src)
    print(f"source CRS: {src['name']}")
    print(f"reprojection: {in_srs if src['horizontal'] else 'header WKT'} -> {out_srs}, Z unchanged")
    if not src["vertical"]:
        print("warning: no vertical CRS in the source; heights are passed through unchanged")

    tiles_dir = grid_dir(cfg) / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    done = done_tiles(eng)
    jobs = []
    for t in grid_tiles(poly.bounds, g.tile_size_m):
        if t["tile_id"] in done or not box(*t["bounds"]).intersects(poly):
            continue
        read = buffered(t["bounds"], g.tile_buffer_m)
        files = index[index.intersects(box(*read))]["filename"]
        if files.empty:
            continue
        stages = tile_pipeline(
            [str(lazdir / f) for f in sorted(files)],
            t["bounds"],
            read,
            tile_outputs(tiles_dir, t["tile_id"]),
            crs=cfg.area.crs,
            in_srs=in_srs,
            out_srs=out_srs,
            resolution=g.resolution_m,
            outlier_k=g.outlier_mean_k,
            outlier_mult=g.outlier_multiplier,
        )
        jobs.append({**t, "files": len(files), "pipeline": stages})
    total = len(jobs) + len(done)
    if limit:
        jobs = jobs[:limit]

    workers = workers or g.workers
    print(f"{len(jobs)} grid tiles to build ({total} in total), {workers} at a time")
    ok, failed, t0 = 0, [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_tile, j): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            row = {"tile_id": j["tile_id"], "bounds": j["bounds"], "files": j["files"]}
            try:
                row.update(fut.result())
            except Exception as e:  # recorded with the error; retried on the next run
                failed.append(j["tile_id"])
                row["error"] = str(e)[:500]
                print(f"failed {j['tile_id']}: {e}")
            record_tile(eng, row, cfg.area.crs)
            if "error" in row:
                continue
            ok += 1
            elapsed = time.time() - t0
            left = (len(jobs) - ok - len(failed)) * elapsed / (ok + len(failed))
            print(
                f"[{ok}/{len(jobs)}] {j['tile_id']}: {row['points']:,} ground pts, "
                f"{row['seconds']} s  (about {left / 60:.0f} min left)"
            )
    log_run(eng, "grid_tiles", {**g.model_dump(), "out_srs": out_srs, "tiles": ok})
    return {
        "done_now": ok,
        "done_total": len(done) + ok,
        "tiles": total,
        "failed": failed,
        "minutes": round((time.time() - t0) / 60, 1),
    }


def _vrt(dst: Path, files: list[str], band: int | None = None) -> Path:
    from osgeo import gdal

    opts = gdal.BuildVRTOptions(bandList=[band] if band else None, srcNodata=NODATA)
    gdal.BuildVRT(str(dst), files, options=opts)
    return dst


def _filled(src: Path, dst: Path, max_px: int) -> Path:
    """Copy src to an uncompressed GeoTIFF and fill nodata by inverse distance."""
    from osgeo import gdal

    gdal.Translate(
        str(dst),
        str(src),
        creationOptions=["TILED=YES", "BIGTIFF=YES"],
    )
    ds = gdal.Open(str(dst), gdal.GA_Update)
    band = ds.GetRasterBand(1)
    if max_px > 0:
        gdal.FillNodata(band, None, max_px, 0)
    band.FlushCache()
    ds = None
    return dst


def _cog(src: Path, dst: Path) -> None:
    from osgeo import gdal

    gdal.Translate(
        str(dst),
        str(src),
        format="COG",
        creationOptions=[
            "COMPRESS=DEFLATE",
            "PREDICTOR=YES",
            "BIGTIFF=IF_SAFER",
            "NUM_THREADS=ALL_CPUS",
            "OVERVIEW_RESAMPLING=AVERAGE",
        ],
    )


def make_mosaic(cfg: Settings, keep_work: bool = False) -> dict:
    """Pass 2: fill gaps, derive nDSM and CHM, write area-wide COGs."""
    import geopandas as gpd
    import rasterio
    from osgeo import gdal
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from rasterio.windows import bounds as win_bounds
    from shapely.geometry import box

    from rooftree import db
    from rooftree.ingest import read_area

    gdal.UseExceptions()
    g = cfg.grid
    eng = db.engine(cfg.db)
    gdir = grid_dir(cfg)
    tiles_dir = gdir / "tiles"
    work = gdir / "work"
    work.mkdir(parents=True, exist_ok=True)

    # finished tiles only, so all three mosaics share one extent
    ids = sorted(done_tiles(eng))
    ids = [t for t in ids if all(Path(p).exists() for p in tile_outputs(tiles_dir, t).values())]
    if not ids:
        raise RuntimeError("no tile rasters; run `rooftree grid tiles`")
    ground = [tile_outputs(tiles_dir, t)["ground"] for t in ids]
    surface = [tile_outputs(tiles_dir, t)["surface"] for t in ids]
    multi = [tile_outputs(tiles_dir, t)["multi"] for t in ids]
    print(f"mosaic of {len(ids)} tiles")

    # gap filling over the whole area avoids seams at tile edges
    t0 = time.time()
    px = lambda m: int(round(m / g.resolution_m))  # noqa: E731
    dtm_f = _filled(_vrt(work / "ground.vrt", ground), work / "dtm_fill.tif", px(g.dtm_fill_m))
    print(f"DTM gaps filled up to {g.dtm_fill_m:g} m ({time.time() - t0:.0f} s)")
    dsm_f = _filled(
        _vrt(work / "surface.vrt", surface, band=1), work / "dsm_fill.tif", px(g.dsm_fill_m)
    )
    share_vrt = _vrt(work / "multi.vrt", multi)
    print(f"DSM gaps filled up to {g.dsm_fill_m:g} m ({time.time() - t0:.0f} s)")

    area = read_area(eng, cfg.area.crs, cfg.area.buffer_m).union_all()
    boundary = read_area(eng, cfg.area.crs, 0).union_all()
    bld = gpd.read_postgis("SELECT geom FROM raw.buildings", eng, geom_col="geom").to_crs(
        cfg.area.crs
    )
    bld_sidx = bld.sindex

    stats = {"land_cells": 0, "canopy_cells": 0, "building_cells": 0}
    with (
        rasterio.open(dtm_f) as dtm_src,
        rasterio.open(dsm_f) as dsm_src,
        rasterio.open(share_vrt) as share_src,
    ):
        prof = dtm_src.profile.copy()
        prof.update(
            driver="GTiff",
            dtype="float32",
            nodata=NODATA,
            count=1,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="deflate",
            predictor=3,
            BIGTIFF="YES",
        )
        outs = {k: rasterio.open(work / f"{k}.tif", "w", **prof) for k in LAYERS}
        try:
            H, W, B = dtm_src.height, dtm_src.width, g.block_px
            for row in range(0, H, B):
                for col in range(0, W, B):
                    win = Window(col, row, min(B, W - col), min(B, H - row))
                    tr = dtm_src.window_transform(win)
                    wb = win_bounds(win, dtm_src.transform)
                    shape = (int(win.height), int(win.width))

                    def read(src, w=win, boundless=False):
                        a = src.read(1, window=w, boundless=boundless, fill_value=NODATA)
                        return np.where(a == NODATA, np.nan, a).astype("float32")

                    # inside the buffered area only
                    inside = rasterize([area], shape, transform=tr, dtype="uint8") == 1
                    if not inside.any():
                        continue
                    # 1-cell pad so 3x3 windows have neighbours at block edges
                    pad = Window(win.col_off - 1, win.row_off - 1, win.width + 2, win.height + 2)
                    dtm_p = read(dtm_src, pad, True)
                    dsm_p = read(dsm_src, pad, True)
                    # cells with no surface return (water, dark roofs) take the ground height
                    dsm_p = np.where(np.isnan(dsm_p), dtm_p, dsm_p)
                    dsm = despike(dsm_p, g.despike_m)[1:-1, 1:-1]
                    dtm = dtm_p[1:-1, 1:-1]
                    share = smooth_share(read(share_src, pad, True))[1:-1, 1:-1]

                    hits = bld_sidx.query(box(*wb))
                    building = np.zeros(shape, dtype=bool)
                    if len(hits):
                        building = (
                            rasterize(bld.geometry.iloc[hits], shape, transform=tr, dtype="uint8")
                            == 1
                        )
                    h = ndsm(dsm, dtm)
                    canopy = canopy_mask(h, share, building, g.canopy_min_m, g.multi_return_min)
                    chm = np.where(canopy, h, 0).astype("float32")
                    chm[np.isnan(h)] = np.nan

                    layers = {"dtm": dtm, "dsm": dsm, "ndsm": h, "chm": chm}
                    for k, a in layers.items():
                        a = np.where(inside & np.isfinite(a), a, NODATA).astype("float32")
                        outs[k].write(a, 1, window=win)

                    # canopy share of land inside the borough (no buffer)
                    land = rasterize([boundary], shape, transform=tr, dtype="uint8") == 1
                    land &= np.isfinite(h)
                    stats["land_cells"] += int(land.sum())
                    stats["canopy_cells"] += int((canopy & land).sum())
                    stats["building_cells"] += int((building & land).sum())
        finally:
            for o in outs.values():
                o.close()
    print(f"nDSM and CHM done ({time.time() - t0:.0f} s)")

    for k in LAYERS:
        _cog(work / f"{k}.tif", gdir / f"bronx_{k}.tif")
        print(f"wrote {gdir / f'bronx_{k}.tif'}")
    if not keep_work:
        for p in work.iterdir():
            p.unlink()

    cell = g.resolution_m**2
    land = stats["land_cells"] or 1
    summary = {
        "land_km2": round(stats["land_cells"] * cell / 1e6, 1),
        "canopy_pct": round(100 * stats["canopy_cells"] / land, 1),
        "building_pct": round(100 * stats["building_cells"] / land, 1),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "grid_mosaic", {**g.model_dump(), **summary})
    return summary
