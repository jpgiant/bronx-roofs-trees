"""Shade snapshots for the web map's sun dial.

For each date and time in [web] shade_times the sun position is computed for the
borough centre. Every 1 m cell is marked as sunlit, shaded by buildings or terrain,
or shaded by trees, by marching from the cell towards the sun over two surfaces:
the DSM, and the DSM with canopy cells set to ground.

Classes: 0 sun, 1 building or terrain shade, 2 tree shade, 255 no data.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rooftree.config import Settings
from rooftree.grid import NODATA, grid_dir
from rooftree.solar import pool_max, ray_steps

SUN, BUILDING, TREE, OUT = 0, 1, 2, 255


def shifted(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[r, c] = a[r + dr, c + dc]; -inf where that falls outside a."""
    H, W = a.shape
    out = np.full_like(a, -np.inf)
    r0, r1 = max(0, -dr), min(H, H - dr)
    c0, c1 = max(0, -dc), min(W, W - dc)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = a[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
    return out


def shadow_mask(
    surf: np.ndarray,
    res: float,
    azimuth: float,
    elevation: float,
    steps: np.ndarray,
    tol: float,
) -> np.ndarray:
    """True where a cell is in shadow for a sun at azimuth/elevation (degrees).

    surf: heights (-inf = no data); a cell is shaded when any cell towards the sun
    rises above the sun line by more than tol.
    """
    if elevation <= 0:
        return np.ones(surf.shape, dtype=bool)
    t = math.tan(math.radians(elevation))
    sx, sy = math.sin(math.radians(azimuth)), math.cos(math.radians(azimuth))
    base = surf + tol
    shade = np.zeros(surf.shape, dtype=bool)
    seen = set()
    for d in steps:
        # rows grow southwards, so the northward component is a negative row offset
        dc, dr = int(round(d * sx / res)), int(round(-d * sy / res))
        if (dr, dc) in seen or (dr, dc) == (0, 0):
            continue
        seen.add((dr, dc))
        dist = math.hypot(dr, dc) * res
        with np.errstate(invalid="ignore"):
            shade |= shifted(surf, dr, dc) - dist * t > base
    return shade


def classify(dsm: np.ndarray, no_trees: np.ndarray, res, az, el, steps, tol) -> np.ndarray:
    """Shade class per cell from the two surfaces."""
    all_ = shadow_mask(dsm, res, az, el, steps, tol)
    bld = shadow_mask(no_trees, res, az, el, steps, tol)
    out = np.where(bld, BUILDING, np.where(all_, TREE, SUN)).astype("uint8")
    out[~np.isfinite(dsm)] = OUT
    return out


def max_reach(elevation: float, relief_m: float, cap_m: float) -> float:
    """Longest shadow worth tracing: tallest relief over the sun angle, capped."""
    if elevation <= 0:
        return cap_m
    return min(cap_m, relief_m / math.tan(math.radians(elevation)))


def _read(src, window):
    a = src.read(1, window=window, boundless=True, fill_value=NODATA).astype("float32")
    return np.where(a == NODATA, np.nan, a)


def run_snapshot(job: dict) -> dict:
    """Worker process: one full-borough shade raster for one sun position."""
    import rasterio
    from rasterio.windows import Window

    t0 = time.time()
    p = job["params"]
    with (
        rasterio.open(job["dsm"]) as dsm_src,
        rasterio.open(job["dtm"]) as dtm_src,
        rasterio.open(job["chm"]) as chm_src,
    ):
        res0 = abs(dsm_src.transform.a)
        k = max(1, int(round(p["cell_m"] / res0)))
        res = res0 * k
        H, W = -(-dsm_src.height // k), -(-dsm_src.width // k)
        tr = dsm_src.transform * dsm_src.transform.scale(k)
        reach = max_reach(job["elevation"], p["relief_m"], p["max_dist_m"])
        steps = ray_steps(reach, res)
        block = int(p["block_m"] / res)
        pad = int(math.ceil(reach / res)) + 1
        profile = {
            "driver": "GTiff",
            "height": H,
            "width": W,
            "count": 1,
            "dtype": "uint8",
            "crs": dsm_src.crs,
            "transform": tr,
            "nodata": OUT,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "BIGTIFF": "IF_SAFER",
        }
        with rasterio.open(job["dst"], "w", **profile) as dst:
            for r in range(0, H, block):
                for c in range(0, W, block):
                    h, w = min(block, H - r), min(block, W - c)
                    # source window in native cells, padded by the shadow reach
                    win = Window(
                        (c - pad) * k, (r - pad) * k, (w + 2 * pad) * k, (h + 2 * pad) * k
                    )
                    dsm, dtm, chm = _read(dsm_src, win), _read(dtm_src, win), _read(chm_src, win)
                    with np.errstate(invalid="ignore"):
                        no_trees = np.where(chm > 0, dtm, dsm)
                    a, b = pool_max(dsm, k), pool_max(no_trees, k)
                    cls = classify(a, b, res, job["azimuth"], job["elevation"], steps, p["tol_m"])
                    dst.write(cls[pad : pad + h, pad : pad + w], 1, window=Window(c, r, w, h))
    return {"id": job["id"], "seconds": round(time.time() - t0, 1)}


def sun_positions(times: list[str], tz: str, lat: float, lon: float) -> list[dict]:
    """Azimuth and elevation for local date-times 'YYYY-MM-DD HH:MM'."""
    import pandas as pd
    import pvlib

    idx = pd.DatetimeIndex(pd.to_datetime(times)).tz_localize(tz)
    pos = pvlib.solarposition.get_solarposition(idx, lat, lon)
    out = []
    for t, az, el in zip(idx, pos["azimuth"], pos["apparent_elevation"], strict=True):
        out.append(
            {
                "id": t.strftime("%m%d_%H%M"),
                "date": t.strftime("%m-%d"),
                "time": t.strftime("%H:%M"),
                "azimuth": round(float(az), 1),
                "elevation": round(float(el), 1),
            }
        )
    return out


def make_shade(cfg: Settings, eng, out: Path) -> list[dict]:
    """Shade class GeoTIFFs (project CRS, 1 m) for every snapshot; returns their records."""
    from rooftree.ingest import read_area

    w = cfg.web
    gdir = grid_dir(cfg)
    rasters = {k: gdir / f"bronx_{k}.tif" for k in ("dsm", "dtm", "chm")}
    for f in rasters.values():
        if not f.exists():
            raise RuntimeError(f"{f} missing; run `rooftree grid mosaic`")
    c = read_area(eng, cfg.area.crs, 0).to_crs(4326).union_all().centroid
    snaps = sun_positions(w.shade_times, w.shade_tz, c.y, c.x)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    params = {
        "cell_m": w.shade_cell_m,
        "block_m": w.shade_block_m,
        "max_dist_m": w.shade_max_dist_m,
        "relief_m": w.shade_relief_m,
        "tol_m": w.shade_tol_m,
    }
    jobs = []
    for s in snaps:
        s["tif"] = str(work / f"shade_{s['id']}.tif")
        if s["elevation"] <= 0:
            print(f"  {s['date']} {s['time']}: sun below the horizon, skipped")
            continue
        jobs.append(
            {**s, "dst": s["tif"], "params": params, **{k: str(v) for k, v in rasters.items()}}
        )
    with ProcessPoolExecutor(max_workers=w.shade_workers) as pool:
        futs = [pool.submit(run_snapshot, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            print(f"  shade {r['id']}: {r['seconds']} s")
    return [s for s in snaps if s["elevation"] > 0]
