"""Canopy from NAIP imagery: image mosaics, LiDAR labels, split blocks, land cover check.

`naip`: download the NAIP tiles of one year and warp them onto one EPSG:6538 grid
(the training year sets the grid; later years reuse it).
`labels`: CHM canopy share per NAIP cell -> 1 / 0 / 255 (ignore), then 1 km blocks
split into train / val / test by canopy-share strata.
`lc-check`: NYC 2017 land cover canopy vs the CHM canopy, per cell and per tract.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rooftree.config import Settings
from rooftree.grid import NODATA, grid_dir, grow, log_run

IGNORE = 255
SPLITS = ("train", "val", "test")
PAD = 16  # cells read around each block so edge rings are whole


# --- pure helpers ----------------------------------------------------------


def shrink(mask: np.ndarray, cells: int) -> np.ndarray:
    """Erode a mask by a disk of the given radius in cells."""
    return ~grow(~mask, cells)


def edge_ring(mask: np.ndarray, cells: int) -> np.ndarray:
    """Cells within `cells` of the mask edge, inside or outside."""
    if cells <= 0:
        return np.zeros_like(mask)
    return grow(mask, cells) & ~shrink(mask, cells)


def label_array(
    share: np.ndarray, valid: np.ndarray, ignore: np.ndarray, min_share: float, valid_min: float
) -> np.ndarray:
    """1 = canopy, 0 = not canopy, 255 = ignore."""
    out = np.where(np.nan_to_num(share, nan=0.0) >= min_share, 1, 0).astype("uint8")
    bad = ignore | ~(np.nan_to_num(valid, nan=0.0) >= valid_min)
    out[bad] = IGNORE
    return out


def block_grid(bounds: tuple[float, float, float, float], size: float) -> list[dict]:
    """Square blocks aligned to multiples of size covering bounds."""
    from shapely.geometry import box

    x0 = math.floor(bounds[0] / size) * size
    y0 = math.floor(bounds[1] / size) * size
    out = []
    y = y0
    while y < bounds[3]:
        x = x0
        while x < bounds[2]:
            bid = f"{int(x / size)}_{int(y / size)}"
            out.append({"block_id": bid, "geom": box(x, y, x + size, y + size)})
            x += size
        y += size
    return out


def assign_splits(
    canopy_share: np.ndarray, shares: list[float], strata: int, seed: int
) -> list[str]:
    """Split names per block: blocks ranked by canopy share into strata, each split by shares."""
    n = len(canopy_share)
    rng = np.random.default_rng(seed)
    order = np.argsort(canopy_share, kind="stable")
    out = [""] * n
    for group in np.array_split(order, max(1, min(strata, n))):
        group = rng.permutation(group)
        k = len(group)
        n_val = int(round(k * shares[1]))
        n_test = int(round(k * shares[2]))
        n_train = max(0, k - n_val - n_test)
        names = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        for i, name in zip(group, names, strict=False):
            out[int(i)] = name
    return out


def scores(tp: float, fp: float, fn: float) -> dict:
    """IoU, precision, recall and F1 in percent."""

    def pct(a, b):
        return round(100 * a / b, 1) if b else None

    return {
        "iou": pct(tp, tp + fp + fn),
        "precision": pct(tp, tp + fp),
        "recall": pct(tp, tp + fn),
        "f1": pct(2 * tp, 2 * tp + fp + fn),
    }


# --- shared --------------------------------------------------------------


def ml_dir(cfg: Settings) -> Path:
    return cfg.paths.data / "ml"


def naip_path(cfg: Settings, year: int) -> Path:
    return ml_dir(cfg) / f"naip_{year}.tif"


def landcover_path(cfg: Settings) -> Path:
    return cfg.paths.data / "landcover" / "bronx_landcover_2017.tif"


def _blocks(shape: tuple[int, int], size: int):
    from rasterio.windows import Window

    for row in range(0, shape[0], size):
        for col in range(0, shape[1], size):
            yield Window(col, row, min(size, shape[1] - col), min(size, shape[0] - row))


def _padded(win, pad: int):
    from rasterio.windows import Window

    return Window(win.col_off - pad, win.row_off - pad, win.width + 2 * pad, win.height + 2 * pad)


def _burn(gdf, shape, transform, bounds):
    """Boolean mask of the geometries touching bounds."""
    from rasterio.features import rasterize
    from shapely.geometry import box

    hits = [] if gdf.empty else gdf.sindex.query(box(*bounds))
    if not len(hits):
        return np.zeros(shape, dtype=bool)
    return rasterize(gdf.geometry.iloc[hits], shape, transform=transform, dtype="uint8") == 1


def _cog(src: Path, dst: Path, resampling: str = "NEAREST") -> None:
    from osgeo import gdal

    gdal.UseExceptions()
    gdal.Translate(
        str(dst),
        str(src),
        format="COG",
        creationOptions=[
            "COMPRESS=DEFLATE",
            "BIGTIFF=IF_SAFER",
            "NUM_THREADS=ALL_CPUS",
            f"OVERVIEW_RESAMPLING={resampling}",
        ],
    )


# --- NAIP ----------------------------------------------------------------


def naip_items(eng, year: int, state: str = ""):
    """NAIP items of one year; state keeps one state's flight (ids start with '<state>_m_')."""
    import geopandas as gpd

    q = f"SELECT id, year, datetime, gsd, href, geom FROM raw.naip_items WHERE year = {int(year)}"
    items = gpd.read_postgis(q, eng, geom_col="geom")
    if state:
        # neighbouring states fly the same quarter quads on other dates
        items = items[items["id"].str.startswith(f"{state}_")]
    return items.reset_index(drop=True)


def _fetch_naip(ua: str, href: str, dest: Path) -> tuple[str, float]:
    import planetary_computer

    from rooftree.http import download, session

    # SAS-signed URL, valid for about an hour; signed per file just before the download
    download(session(ua), planetary_computer.sign(href), dest)
    return dest.name, dest.stat().st_size / 1e6


def make_naip(cfg: Settings, year: int, workers: int | None = None) -> dict:
    """Download one NAIP year and warp it onto the project grid."""
    import rasterio
    from osgeo import gdal

    from rooftree import db
    from rooftree.ingest import read_area

    gdal.UseExceptions()
    t0 = time.time()
    eng = db.engine(cfg.db)
    items = naip_items(eng, year, cfg.ml.naip_state)
    if items.empty:
        raise RuntimeError(
            f"no NAIP items for {year} in raw.naip_items; run `rooftree ingest --only naip`"
        )
    tiles = cfg.paths.raw / "naip" / str(year)
    jobs = {r.id: (r.href, tiles / f"{r.id}.tif") for r in items.itertuples()}
    todo = {k: v for k, v in jobs.items() if not v[1].exists()}
    mb = 0.0
    with ThreadPoolExecutor(max_workers=workers or cfg.ml.workers) as ex:
        futs = [ex.submit(_fetch_naip, cfg.sources.user_agent, h, d) for h, d in todo.values()]
        for i, f in enumerate(as_completed(futs), 1):
            name, size = f.result()
            mb += size
            print(f"  naip {year}: {i}/{len(todo)} downloaded ({name}, {size:.0f} MB)")

    out = naip_path(cfg, year)
    out.parent.mkdir(parents=True, exist_ok=True)
    ref = naip_path(cfg, cfg.ml.train_year)
    if year != cfg.ml.train_year and ref.exists():
        # same grid as the training year, cell for cell
        info = gdal.Info(str(ref), format="json")
        res = abs(info["geoTransform"][1])
        x0, y1 = info["geoTransform"][0], info["geoTransform"][3]
        b = (x0, y1 - res * info["size"][1], x0 + res * info["size"][0], y1)
        grid = {"outputBounds": b, "xRes": res, "yRes": res}
    else:
        if year != cfg.ml.train_year:
            print(f"note: {ref.name} not found; grid taken from the {year} tiles")
        res = float(items["gsd"].max())
        area = read_area(eng, cfg.area.crs, cfg.area.buffer_m)
        grid = {
            "outputBounds": tuple(area.total_bounds),
            "xRes": res,
            "yRes": res,
            "targetAlignedPixels": True,
        }
    # first four bands only (red, green, blue, NIR); any mask or alpha band is left out
    vrt = tiles / f"naip_{year}.vrt"
    gdal.BuildVRT(str(vrt), [str(d) for _, d in jobs.values()], bandList=[1, 2, 3, 4])
    if out.exists():
        out.unlink()
    # finer source pixels are averaged into each cell; same-size pixels are interpolated
    alg = "average" if float(items["gsd"].min()) < res - 1e-6 else "bilinear"
    print(f"  warping {len(jobs)} tiles to {out.name} ({res:g} m, {alg}) ...")
    gdal.Warp(
        str(out),
        str(vrt),
        format="COG",
        dstSRS=f"EPSG:{cfg.area.crs}",
        resampleAlg=alg,
        dstNodata=0,
        multithread=True,
        warpMemoryLimit=1024,
        creationOptions=[
            "COMPRESS=DEFLATE",
            "PREDICTOR=YES",
            "BIGTIFF=IF_SAFER",
            "NUM_THREADS=ALL_CPUS",
            "OVERVIEW_RESAMPLING=AVERAGE",
        ],
        **grid,
    )
    dates = items["datetime"].dropna()
    with rasterio.open(out) as ds:
        bands = ds.count
    summary = {
        "year": year,
        "tiles": len(jobs),
        "bands": bands,
        "downloaded_mb": round(mb),
        "gsd_m": res,
        "source_gsd_m": float(items["gsd"].min()),
        "resampling": alg,
        "dates": [str(dates.min())[:10], str(dates.max())[:10]] if len(dates) else None,
        "file": str(out),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "ml naip", summary)
    return summary


# --- labels and blocks ---------------------------------------------------


def make_labels(cfg: Settings) -> dict:
    """LiDAR canopy labels on the training NAIP grid, then split blocks."""
    import geopandas as gpd
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from rasterio.windows import bounds as win_bounds
    from rasterio.windows import from_bounds

    from rooftree import db
    from rooftree.grid import read_layer

    from osgeo import gdal

    gdal.UseExceptions()
    t0 = time.time()
    m = cfg.ml
    eng = db.engine(cfg.db)
    naip = naip_path(cfg, m.train_year)
    chm_path = grid_dir(cfg) / "bronx_chm.tif"
    for p in (naip, chm_path):
        if not p.exists():
            raise RuntimeError(f"missing {p}; run `rooftree ml naip` / `rooftree grid mosaic`")
    crs = cfg.area.crs
    boundary = gpd.read_postgis("SELECT geom FROM raw.boundary", eng, geom_col="geom").to_crs(crs)
    bld = gpd.read_postgis("SELECT geom FROM raw.buildings", eng, geom_col="geom").to_crs(crs)
    structs = read_layer(eng, "raw.structures", crs)

    work = ml_dir(cfg) / "work"
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / f"labels_{m.train_year}.tif"
    counts = np.zeros(256, dtype=np.int64)
    with rasterio.open(naip) as img, rasterio.open(chm_path) as chm:
        res = abs(img.transform.a)
        edge_px = math.ceil(m.edge_ignore_m / res)
        struct_px = math.ceil(m.structure_ignore_m / res)
        prof = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": img.width,
            "height": img.height,
            "crs": img.crs,
            "transform": img.transform,
            "nodata": IGNORE,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "BIGTIFF": "IF_SAFER",
        }
        with rasterio.open(tmp, "w", **prof) as out:
            for win in _blocks((img.height, img.width), cfg.grid.block_px):
                pad = _padded(win, PAD)
                tr_p = img.window_transform(pad)
                shape_p = (int(pad.height), int(pad.width))
                b_p = win_bounds(pad, img.transform)

                # CHM canopy and coverage share per NAIP cell (area average)
                cw = from_bounds(*b_p, transform=chm.transform).round_offsets().round_lengths()
                cw = _padded(cw, 2)
                a = chm.read(1, window=cw, boundless=True, fill_value=NODATA)
                ok = (a != NODATA) & np.isfinite(a)
                canopy = np.where(ok, (a > 0).astype("float32"), np.nan).astype("float32")
                share = np.full(shape_p, np.nan, dtype="float32")
                valid = np.zeros(shape_p, dtype="float32")
                kw = {
                    "src_transform": chm.window_transform(cw),
                    "src_crs": chm.crs,
                    "dst_transform": tr_p,
                    "dst_crs": img.crs,
                    "resampling": Resampling.average,
                }
                reproject(canopy, share, src_nodata=np.nan, dst_nodata=np.nan, **kw)
                reproject(ok.astype("float32"), valid, **kw)

                # ignore: footprint edge ring, bridges, outside the borough, no image
                ignore = edge_ring(_burn(bld, shape_p, tr_p, b_p), edge_px)
                ignore |= grow(_burn(structs, shape_p, tr_p, b_p), struct_px)
                ignore |= ~_burn(boundary, shape_p, tr_p, b_p)
                pix = img.read(window=pad, boundless=True, fill_value=0)
                ignore |= (pix == 0).all(axis=0)

                lab = label_array(share, valid, ignore, m.label_min_share, m.valid_min_share)
                crop = (slice(PAD, PAD + int(win.height)), slice(PAD, PAD + int(win.width)))
                lab = lab[crop]
                out.write(lab, 1, window=win)
                counts += np.bincount(lab.ravel(), minlength=256)
    labels = ml_dir(cfg) / f"labels_{m.train_year}.tif"
    _cog(tmp, labels)
    tmp.unlink()

    blocks = make_blocks(cfg, eng, labels, boundary)
    n_lab = int(counts[0] + counts[1])
    total = int(counts.sum()) or 1
    summary = {
        "file": str(labels),
        "cells": total,
        "canopy_pct": round(100 * counts[1] / n_lab, 1) if n_lab else None,
        "ignore_pct": round(100 * counts[IGNORE] / total, 1),
        "blocks": blocks,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "ml labels", {**cfg.ml.model_dump(), **summary})
    return summary


def make_blocks(cfg: Settings, eng, labels: Path, boundary) -> dict:
    """1 km blocks over the borough with label counts and a train / val / test split."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import from_bounds
    from sqlalchemy import text

    m = cfg.ml
    area = boundary.union_all()
    rows = []
    with rasterio.open(labels) as src:
        for b in block_grid(tuple(boundary.total_bounds), m.block_m):
            land = b["geom"].intersection(area).area / b["geom"].area
            if land < m.min_land_share:
                continue
            w = from_bounds(*b["geom"].bounds, transform=src.transform).round_offsets()
            w = w.round_lengths()
            a = src.read(1, window=w, boundless=True, fill_value=IGNORE)
            c = np.bincount(a.ravel(), minlength=256)
            n = int(c[0] + c[1])
            if n == 0:
                continue
            rows.append(
                {
                    **b,
                    "land_share": round(land, 3),
                    "canopy_px": int(c[1]),
                    "other_px": int(c[0]),
                    "ignore_px": int(c[IGNORE]),
                    "canopy_share": round(c[1] / n, 3),
                }
            )
    gdf = gpd.GeoDataFrame(rows, geometry="geom", crs=cfg.area.crs)
    gdf["split"] = assign_splits(gdf["canopy_share"].to_numpy(), m.splits, m.strata, m.seed)
    with eng.begin() as con:
        con.execute(text("TRUNCATE ml.blocks"))
    gdf.to_postgis("blocks", eng, schema="ml", if_exists="append", index=False)

    out = {}
    for name in SPLITS:
        g = gdf[gdf["split"] == name]
        lab = g["canopy_px"].sum() + g["other_px"].sum()
        out[name] = {
            "blocks": len(g),
            "canopy_pct": round(100 * g["canopy_px"].sum() / lab, 1) if lab else None,
        }
    return out


# --- land cover check ----------------------------------------------------


def make_lc_check(cfg: Settings) -> dict:
    """NYC 2017 land cover canopy vs CHM canopy on the CHM grid, overall and per tract."""
    import pandas as pd
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import bounds as win_bounds
    from rasterio.windows import from_bounds
    from shapely.geometry import box
    from sqlalchemy import text

    from rooftree import db
    from rooftree.trees import tract_land

    from osgeo import gdal

    gdal.UseExceptions()
    t0 = time.time()
    eng = db.engine(cfg.db)
    lc_path = landcover_path(cfg)
    chm_path = grid_dir(cfg) / "bronx_chm.tif"
    for p in (lc_path, chm_path):
        if not p.exists():
            raise RuntimeError(
                f"missing {p}; run `rooftree ingest --only landcover` / `rooftree grid mosaic`"
            )
    tracts = tract_land(eng, cfg.area.crs)
    n = len(tracts)
    land = np.zeros(n + 1)
    chm_can = np.zeros(n + 1)
    lc_can = np.zeros(n + 1)
    tp = fp = fn = 0

    work = cfg.paths.data / "landcover" / "work"
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / "lc_canopy_share.tif"
    with rasterio.open(chm_path) as chm, rasterio.open(lc_path) as lc:
        cell = abs(chm.transform.a) * abs(chm.transform.e)
        lc_nodata = lc.nodata if lc.nodata is not None else 0
        prof = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": chm.width,
            "height": chm.height,
            "crs": chm.crs,
            "transform": chm.transform,
            "nodata": IGNORE,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "BIGTIFF": "IF_SAFER",
        }
        with rasterio.open(tmp, "w", **prof) as out:
            for win in _blocks((chm.height, chm.width), cfg.grid.block_px):
                b = win_bounds(win, chm.transform)
                hits = tracts.sindex.query(box(*b))
                shape = (int(win.height), int(win.width))
                tr = chm.window_transform(win)
                share_out = np.full(shape, IGNORE, dtype="uint8")
                if len(hits):
                    # land cover window in its own CRS, a few cells wider
                    lb = transform_bounds(chm.crs, lc.crs, *b)
                    lw = from_bounds(*lb, transform=lc.transform).round_offsets().round_lengths()
                    lw = _padded(lw, 4)
                    c = lc.read(1, window=lw, boundless=True, fill_value=lc_nodata)
                    src = np.where(
                        c == lc_nodata, np.nan, (c == cfg.ml.canopy_class).astype("float32")
                    ).astype("float32")
                    share = np.full(shape, np.nan, dtype="float32")
                    reproject(
                        src,
                        share,
                        src_transform=lc.window_transform(lw),
                        src_crs=lc.crs,
                        dst_transform=tr,
                        dst_crs=chm.crs,
                        resampling=Resampling.average,
                        src_nodata=np.nan,
                        dst_nodata=np.nan,
                    )
                    ids = rasterize(
                        ((tracts.geometry.iloc[i], i + 1) for i in hits),
                        out_shape=shape,
                        transform=tr,
                        fill=0,
                        dtype="int32",
                    )
                    a = chm.read(1, window=win)
                    ok = (ids > 0) & (a != NODATA) & np.isfinite(a) & np.isfinite(share)
                    ours = ok & (a > 0)
                    theirs = ok & (share >= 0.5)
                    land += np.bincount(ids[ok], minlength=n + 1)
                    chm_can += np.bincount(ids[ours], minlength=n + 1)
                    lc_can += np.bincount(ids[theirs], minlength=n + 1)
                    tp += int((ours & theirs).sum())
                    fp += int((ours & ~theirs).sum())
                    fn += int((~ours & theirs).sum())
                    fin = np.isfinite(share)
                    share_out[fin] = np.round(100 * share[fin]).astype("uint8")
                out.write(share_out, 1, window=win)
    share_path = cfg.paths.data / "landcover" / "bronx_lc_canopy_share.tif"
    _cog(tmp, share_path, "AVERAGE")
    tmp.unlink()

    df = pd.DataFrame(
        {
            "geoid": tracts["geoid"].astype(str),
            "land_m2": land[1:] * cell,
            "chm_pct": np.where(land[1:] > 0, 100 * chm_can[1:] / np.maximum(land[1:], 1), np.nan),
            "lc_pct": np.where(land[1:] > 0, 100 * lc_can[1:] / np.maximum(land[1:], 1), np.nan),
        }
    )
    df["diff_pct"] = df["chm_pct"] - df["lc_pct"]
    with eng.begin() as con:
        con.execute(text("TRUNCATE results.tract_landcover"))
        con.execute(
            text(
                "INSERT INTO results.tract_landcover (geoid, land_m2, chm_pct, lc_pct, diff_pct) "
                "VALUES (:geoid, :land_m2, :chm_pct, :lc_pct, :diff_pct)"
            ),
            [
                {
                    k: (None if isinstance(v, float) and math.isnan(v) else v)
                    for k, v in {
                        "geoid": r.geoid,
                        "land_m2": float(r.land_m2),
                        "chm_pct": float(r.chm_pct),
                        "lc_pct": float(r.lc_pct),
                        "diff_pct": float(r.diff_pct),
                    }.items()
                }
                for r in df.itertuples()
            ],
        )
    ok = df.dropna()
    total = float(land[1:].sum()) or 1.0
    summary = {
        "land_km2": round(total * cell / 1e6, 1),
        "chm_canopy_pct": round(100 * float(chm_can[1:].sum()) / total, 1),
        "lc_canopy_pct": round(100 * float(lc_can[1:].sum()) / total, 1),
        "cells": scores(tp, fp, fn),
        "tracts": len(ok),
        "tract_r": round(float(ok["chm_pct"].corr(ok["lc_pct"])), 3) if len(ok) > 2 else None,
        "tract_mean_abs_diff": round(float(ok["diff_pct"].abs().mean()), 1) if len(ok) else None,
        "share_file": str(share_path),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "ml lc-check", summary)
    return summary
