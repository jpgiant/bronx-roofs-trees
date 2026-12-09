"""Canopy change between the training year and the apply year, from the U-Net maps.

`change`: the same clean-up on both maps (small holes filled, small patches dropped),
canopy per tract for both years, a change class raster (1 m) and canopy share change
(10 m); a noise floor from stable areas (forest interior lost, open interior gained).
`points`: random check points per change class for marking in QGIS, then their scores.
`ref`: both maps against the 2021 NYC land cover and its 2017-2021 canopy change.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from rooftree.config import Settings
from rooftree.grid import log_run
from rooftree.ml import IGNORE, _blocks, _cog, ml_dir, scores
from rooftree.unet import canopy_path

# change classes in canopy_change.tif
NONE, KEPT, LOST, GAINED = 0, 1, 2, 3
CLASS_NAMES = {NONE: "no_canopy", KEPT: "kept", LOST: "lost", GAINED: "gained"}
SHARE_NODATA = -128
PAD = 64
EIGHT = np.ones((3, 3), dtype=bool)


# --- pure helpers ----------------------------------------------------------


def small_parts(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Components of mask smaller than min_px that do not touch the array edge."""
    from scipy import ndimage

    if min_px <= 1 or not mask.any():
        return np.zeros_like(mask)
    lab, n = ndimage.label(mask, structure=EIGHT)
    if n == 0:
        return np.zeros_like(mask)
    size = np.bincount(lab.ravel())
    small = size < min_px
    small[0] = False
    # parts cut by the edge may continue outside; kept as large
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    small[edge] = False
    return small[lab]


def clean(canopy: np.ndarray, valid: np.ndarray, hole_px: int, patch_px: int) -> np.ndarray:
    """Fill small holes inside canopy, then drop small canopy patches."""
    c = canopy & valid
    c = c | small_parts(~c & valid, hole_px)
    return c & ~small_parts(c, patch_px)


def change_classes(c0: np.ndarray, c1: np.ndarray, valid: np.ndarray, min_px: int) -> np.ndarray:
    """0 none, 1 kept, 2 lost, 3 gained, 255 no data; lost/gained patches < min_px unchanged."""
    lost = c0 & ~c1 & valid
    gained = ~c0 & c1 & valid
    lost &= ~small_parts(lost, min_px)
    gained &= ~small_parts(gained, min_px)
    out = np.full(c0.shape, IGNORE, dtype="uint8")
    out[valid] = np.where(c0[valid], KEPT, NONE)
    out[lost] = LOST
    out[gained] = GAINED
    return out


def interior(mask: np.ndarray, px: int) -> np.ndarray:
    """Cells of mask at least px cells from any cell outside it."""
    from scipy import ndimage

    if not mask.any():
        return np.zeros_like(mask)
    return ndimage.distance_transform_edt(mask) >= px


def share_change(c0: np.ndarray, c1: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    """Canopy share change in percent points per k x k cell (int8, -128 = no data)."""
    h, w = c0.shape
    H, W = -(-h // k) * k, -(-w // k) * k

    def pad(a):
        out = np.zeros((H, W), dtype="float32")
        out[:h, :w] = a
        return out.reshape(H // k, k, W // k, k).sum(axis=(1, 3))

    n = pad(valid)
    d = pad(c1 & valid) - pad(c0 & valid)
    out = np.full(n.shape, SHARE_NODATA, dtype="int8")
    ok = n >= 0.5 * k * k
    out[ok] = np.round(100 * d[ok] / n[ok]).astype("int8")
    return out


def artefact_pts(can0: float, land: float, loss_rate: float, gain_rate: float) -> float:
    """Change in points expected from noise alone: stable-area loss and gain rates."""
    if land <= 0:
        return 0.0
    return 100 * (gain_rate * (land - can0) - loss_rate * can0) / land


# --- change ---------------------------------------------------------------


def change_path(cfg: Settings) -> Path:
    return ml_dir(cfg) / f"canopy_change_{cfg.ml.train_year}_{cfg.ml.apply_year}.tif"


def share_path(cfg: Settings) -> Path:
    return ml_dir(cfg) / f"canopy_share_change_{cfg.ml.train_year}_{cfg.ml.apply_year}.tif"


def make_change(cfg: Settings) -> dict:
    """Canopy change per cell, 10 m cell and tract, with a noise floor from stable areas."""
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from rasterio.windows import bounds as win_bounds
    from shapely.geometry import box
    from sqlalchemy import text

    from rooftree import db
    from rooftree.trees import tract_land

    t0 = time.time()
    c = cfg.change
    y0, y1 = cfg.ml.train_year, cfg.ml.apply_year
    eng = db.engine(cfg.db)
    p0, p1 = canopy_path(cfg, y0), canopy_path(cfg, y1)
    for p in (p0, p1):
        if not p.exists():
            raise RuntimeError(f"missing {p}; run `rooftree ml evaluate` / `ml predict --year`")
    tracts = tract_land(eng, cfg.area.crs)
    n = len(tracts)
    land = np.zeros(n + 1)
    can0 = np.zeros(n + 1)
    can1 = np.zeros(n + 1)
    lost = np.zeros(n + 1)
    gained = np.zeros(n + 1)
    stable = {"forest": 0, "forest_lost": 0, "open": 0, "open_gained": 0}

    work = ml_dir(cfg) / "work"
    work.mkdir(parents=True, exist_ok=True)
    tmp_c = work / change_path(cfg).name
    tmp_s = work / share_path(cfg).name
    k = c.share_cell_px
    block = cfg.grid.block_px // k * k  # whole share cells per block
    with rasterio.open(p0) as a0, rasterio.open(p1) as a1:
        if a0.transform != a1.transform or a0.shape != a1.shape:
            raise RuntimeError(f"{p0.name} and {p1.name} are on different grids")
        res = abs(a0.transform.a)
        cell = res * res
        hole_px = int(round(c.hole_fill_m2 / cell))
        patch_px = int(round(c.min_patch_m2 / cell))
        change_px = int(round(c.min_change_m2 / cell))
        inner_px = int(round(c.interior_m / res))
        pad = max(PAD, inner_px + 2)
        prof = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": a0.width,
            "height": a0.height,
            "crs": a0.crs,
            "transform": a0.transform,
            "nodata": IGNORE,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "BIGTIFF": "IF_SAFER",
        }
        sprof = {
            **prof,
            "dtype": "int8",
            "nodata": SHARE_NODATA,
            "width": -(-a0.width // k),
            "height": -(-a0.height // k),
            "transform": a0.transform * a0.transform.scale(k, k),
            "blockxsize": 256,
            "blockysize": 256,
        }
        with rasterio.open(tmp_c, "w", **prof) as oc, rasterio.open(tmp_s, "w", **sprof) as os_:
            for win in _blocks(a0.shape, block):
                big = Window(win.col_off - pad, win.row_off - pad,
                             win.width + 2 * pad, win.height + 2 * pad)
                r0 = a0.read(1, window=big, boundless=True, fill_value=IGNORE)
                r1 = a1.read(1, window=big, boundless=True, fill_value=IGNORE)
                valid = (r0 != IGNORE) & (r1 != IGNORE)
                core = (slice(pad, pad + int(win.height)), slice(pad, pad + int(win.width)))
                sw = Window(win.col_off // k, win.row_off // k,
                            -(-int(win.width) // k), -(-int(win.height) // k))
                if not valid[core].any():
                    oc.write(np.full(valid[core].shape, IGNORE, "uint8"), 1, window=win)
                    shape = (int(sw.height), int(sw.width))
                    os_.write(np.full(shape, SHARE_NODATA, "int8"), 1, window=sw)
                    continue
                c0 = clean(r0 == 1, valid, hole_px, patch_px)
                c1 = clean(r1 == 1, valid, hole_px, patch_px)
                cls = change_classes(c0, c1, valid, change_px)
                # stable areas: deep inside 2017 forest, deep inside 2017 open ground
                forest = interior(c0, inner_px)[core] & valid[core]
                open_ = interior(~c0 & valid, inner_px)[core]

                v, k0, k1, cl = valid[core], c0[core], c1[core], cls[core]
                oc.write(cl, 1, window=win)
                os_.write(share_change(k0, k1, v, k), 1, window=sw)
                stable["forest"] += int(forest.sum())
                stable["forest_lost"] += int((forest & ~k1).sum())
                stable["open"] += int(open_.sum())
                stable["open_gained"] += int((open_ & k1).sum())

                b = win_bounds(win, a0.transform)
                hits = tracts.sindex.query(box(*b))
                if not len(hits):
                    continue
                ids = rasterize(
                    ((tracts.geometry.iloc[i], i + 1) for i in hits),
                    out_shape=v.shape,
                    transform=a0.window_transform(win),
                    fill=0,
                    dtype="int32",
                )
                ok = v & (ids > 0)
                land += np.bincount(ids[ok], minlength=n + 1)
                can0 += np.bincount(ids[ok & k0], minlength=n + 1)
                can1 += np.bincount(ids[ok & k1], minlength=n + 1)
                lost += np.bincount(ids[ok & (cl == LOST)], minlength=n + 1)
                gained += np.bincount(ids[ok & (cl == GAINED)], minlength=n + 1)
    _cog(tmp_c, change_path(cfg))
    _cog(tmp_s, share_path(cfg), "AVERAGE")
    tmp_c.unlink()
    tmp_s.unlink()

    loss_rate = stable["forest_lost"] / stable["forest"] if stable["forest"] else 0.0
    gain_rate = stable["open_gained"] / stable["open"] if stable["open"] else 0.0
    df = pd.DataFrame(
        {
            "geoid": tracts["geoid"].astype(str),
            "land_m2": land[1:] * cell,
            "canopy0_pct": 100 * can0[1:] / np.maximum(land[1:], 1),
            "canopy1_pct": 100 * can1[1:] / np.maximum(land[1:], 1),
            "lost_m2": lost[1:] * cell,
            "gained_m2": gained[1:] * cell,
        }
    )
    df["change_pts"] = df["canopy1_pct"] - df["canopy0_pct"]
    df["noise_pts"] = [
        artefact_pts(a, b, loss_rate, gain_rate) for a, b in zip(can0[1:], land[1:], strict=True)
    ]
    df["adjusted_pts"] = df["change_pts"] - df["noise_pts"]
    df["beyond_noise"] = df["adjusted_pts"].abs() >= c.min_change_pts
    df["year0"] = y0
    df["year1"] = y1
    df = df[df["land_m2"] > 0].copy()
    with eng.begin() as con:
        con.execute(text("TRUNCATE results.tract_canopy_change"))
    df.to_sql("tract_canopy_change", eng, schema="results", if_exists="append", index=False)

    L, C0, C1 = land[1:].sum(), can0[1:].sum(), can1[1:].sum()
    change = 100 * (C1 - C0) / L if L else 0.0
    noise = artefact_pts(C0, L, loss_rate, gain_rate)
    with eng.connect() as con:
        pr = con.execute(
            text(
                "SELECT avg(c.adjusted_pts) FILTER (WHERE s.priority_order <= 20), "
                "avg(c.adjusted_pts) FILTER (WHERE s.priority_order > 20) "
                "FROM results.tract_canopy_change c JOIN results.tract_stats s USING (geoid)"
            )
        ).first()
    summary = {
        "years": [y0, y1],
        "land_km2": round(L * cell / 1e6, 1),
        "canopy0_pct": round(100 * C0 / L, 1) if L else None,
        "canopy1_pct": round(100 * C1 / L, 1) if L else None,
        "change_pts": round(change, 2),
        "stable_forest_loss_pct": round(100 * loss_rate, 2),
        "stable_open_gain_pct": round(100 * gain_rate, 2),
        "noise_pts": round(noise, 2),
        "adjusted_pts": round(change - noise, 2),
        "lost_km2": round(lost[1:].sum() * cell / 1e6, 2),
        "gained_km2": round(gained[1:].sum() * cell / 1e6, 2),
        "tracts": len(df),
        "tracts_loss": int((df["beyond_noise"] & (df["adjusted_pts"] < 0)).sum()),
        "tracts_gain": int((df["beyond_noise"] & (df["adjusted_pts"] > 0)).sum()),
        "top20_priority_adjusted_pts": None if pr[0] is None else round(float(pr[0]), 2),
        "other_adjusted_pts": None if pr[1] is None else round(float(pr[1]), 2),
        "change_file": str(change_path(cfg)),
        "share_file": str(share_path(cfg)),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "ml change", {**c.model_dump(), **summary})
    return summary


# --- check points ---------------------------------------------------------


def points_path(cfg: Settings) -> Path:
    return ml_dir(cfg) / f"check_points_{cfg.ml.apply_year}.gpkg"


def make_points(cfg: Settings) -> dict:
    """Random points per change class, written for marking in QGIS (existing file kept)."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import Window
    from shapely.geometry import Point

    out = points_path(cfg)
    if out.exists():
        raise RuntimeError(f"{out} exists (marks may be in it); delete it to draw new points")
    src_p = change_path(cfg)
    if not src_p.exists():
        raise RuntimeError(f"missing {src_p}; run `rooftree ml change`")
    rng = np.random.default_rng(cfg.change.seed)
    per = cfg.change.points_per_class
    rows = []
    with rasterio.open(src_p) as src:
        # sample from overview-free reads of random blocks until each class has enough
        need = {k: per for k in CLASS_NAMES}
        tries = 0
        while any(need.values()) and tries < 5000:
            tries += 1
            r = int(rng.integers(0, max(1, src.height - 256)))
            col = int(rng.integers(0, max(1, src.width - 256)))
            a = src.read(1, window=Window(col, r, 256, 256))
            for k in [k for k, v in need.items() if v]:
                ys, xs = np.nonzero(a == k)
                if len(ys):
                    i = int(rng.integers(len(ys)))
                    x, y = src.xy(r + int(ys[i]), col + int(xs[i]))
                    rows.append({"klass": CLASS_NAMES[k], "geometry": Point(x, y)})
                    need[k] -= 1
        crs = src.crs
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    gdf = gdf.sample(frac=1, random_state=cfg.change.seed).reset_index(drop=True)
    gdf.insert(0, "pid", range(1, len(gdf) + 1))
    # filled in by hand: 1 canopy, 0 not canopy; left empty when unsure
    gdf["truth0"] = pd_na_int(len(gdf))
    gdf["truth1"] = pd_na_int(len(gdf))
    gdf.to_file(out, layer="points", driver="GPKG")
    return {"file": str(out), "points": len(gdf), "per_class": gdf["klass"].value_counts().to_dict()}


def pd_na_int(n: int):
    import pandas as pd

    return pd.array([pd.NA] * n, dtype="Int64")


def score_points(cfg: Settings) -> dict:
    """Map vs hand marks per year, and change classes confirmed by the marks."""
    import geopandas as gpd

    p = points_path(cfg)
    if not p.exists():
        raise RuntimeError(f"missing {p}; run `rooftree ml points`")
    g = gpd.read_file(p, layer="points")
    out = {"points": len(g)}
    for yr, col, mapped in (
        (cfg.ml.train_year, "truth0", g["klass"].isin(["kept", "lost"])),
        (cfg.ml.apply_year, "truth1", g["klass"].isin(["kept", "gained"])),
    ):
        m = g[col].notna()
        t = g.loc[m, col].astype(int) == 1
        pr = mapped[m]
        out[str(yr)] = {
            "marked": int(m.sum()),
            "agree_pct": round(100 * float((t == pr).mean()), 1) if m.any() else None,
            **scores(int((t & pr).sum()), int((~t & pr).sum()), int((t & ~pr).sum())),
        }
    both = g["truth0"].notna() & g["truth1"].notna()
    conf = {}
    for name in ("lost", "gained"):
        s = g[both & (g["klass"] == name)]
        if name == "lost":
            ok = (s["truth0"] == 1) & (s["truth1"] == 0)
        else:
            ok = (s["truth0"] == 0) & (s["truth1"] == 1)
        conf[name] = {"marked": len(s), "confirmed_pct": round(100 * float(ok.mean()), 1)
                      if len(s) else None}
    out["change_confirmed"] = conf
    return out


# --- 2021 NYC reference ---------------------------------------------------


def ref_dir(cfg: Settings) -> Path:
    return cfg.paths.data / "landcover"


def compare_ref(cfg: Settings) -> dict:
    """Apply-year map vs 2021 land cover canopy; change map vs 2017-2021 canopy change."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import bounds as win_bounds
    from rasterio.windows import from_bounds

    from rooftree import db
    from rooftree.ml import _padded

    t0 = time.time()
    c = cfg.change
    lc_p = ref_dir(cfg) / "bronx_landcover_2021.tif"
    ch_p = ref_dir(cfg) / "bronx_canopychange_2017_2021.tif"
    for p in (lc_p, ch_p, change_path(cfg)):
        if not p.exists():
            raise RuntimeError(
                f"missing {p}; run `rooftree ingest --only canopy2021` / `rooftree ml change`"
            )
    level = [0, 0, 0]  # tp fp fn: model canopy (apply year) vs 2021 land cover
    loss = [0, 0, 0]  # model lost vs reference loss
    gain = [0, 0, 0]
    area = {"ref_canopy": 0, "ref_loss": 0, "ref_gain": 0, "cells": 0}

    def shares(ds, tests, win_b, shape, tr, crs):
        """Share of each code test per target cell (NaN = no data), from one read."""
        lb = transform_bounds(crs, ds.crs, *win_b)
        lw = _padded(from_bounds(*lb, transform=ds.transform).round_offsets().round_lengths(), 4)
        nod = ds.nodata if ds.nodata is not None else 0
        a = ds.read(1, window=lw, boundless=True, fill_value=nod)
        out = []
        for test in tests:
            src = np.where(a == nod, np.nan, test(a).astype("float32")).astype("float32")
            dst = np.full(shape, np.nan, dtype="float32")
            reproject(src, dst, src_transform=ds.window_transform(lw), src_crs=ds.crs,
                      dst_transform=tr, dst_crs=crs, resampling=Resampling.average,
                      src_nodata=np.nan, dst_nodata=np.nan)
            out.append(dst)
        return out

    def add(acc, ours, theirs):
        acc[0] += int((ours & theirs).sum())
        acc[1] += int((ours & ~theirs).sum())
        acc[2] += int((~ours & theirs).sum())

    with rasterio.open(change_path(cfg)) as cs, rasterio.open(lc_p) as lc, \
            rasterio.open(ch_p) as ch:
        # small blocks: the references are 6 in cells (about 44 per model cell)
        for win in _blocks(cs.shape, 512):
            cl = cs.read(1, window=win)
            v = cl != IGNORE
            if not v.any():
                continue
            b = win_bounds(win, cs.transform)
            tr = cs.window_transform(win)
            (can,) = shares(lc, [lambda a: a == c.ref_canopy_class], b, cl.shape, tr, cs.crs)
            # cells outside 2017 and 2021 canopy may be no data in the change reference
            lo, ga = shares(
                ch,
                [lambda a: a == c.ref_loss_code, lambda a: a == c.ref_gain_code],
                b, cl.shape, tr, cs.crs,
            )
            ok = v & np.isfinite(can)
            theirs = np.nan_to_num(can) >= 0.5
            ours = (cl == KEPT) | (cl == GAINED)
            add(level, ours[ok], theirs[ok])
            ref_lo = np.nan_to_num(lo) >= 0.5
            ref_ga = np.nan_to_num(ga) >= 0.5
            add(loss, (cl == LOST)[ok], ref_lo[ok])
            add(gain, (cl == GAINED)[ok], ref_ga[ok])
            area["cells"] += int(ok.sum())
            area["ref_canopy"] += int((theirs & ok).sum())
            area["ref_loss"] += int((ref_lo & ok).sum())
            area["ref_gain"] += int((ref_ga & ok).sum())
        cell = abs(cs.transform.a) ** 2
    n = area["cells"] or 1
    summary = {
        "land_km2": round(area["cells"] * cell / 1e6, 1),
        "ref_canopy_2021_pct": round(100 * area["ref_canopy"] / n, 1),
        "model_canopy_pct": round(100 * (level[0] + level[1]) / n, 1),
        "level": scores(*level),
        "ref_loss_km2": round(area["ref_loss"] * cell / 1e6, 2),
        "ref_gain_km2": round(area["ref_gain"] * cell / 1e6, 2),
        "model_loss_km2": round((loss[0] + loss[1]) * cell / 1e6, 2),
        "model_gain_km2": round((gain[0] + gain[1]) * cell / 1e6, 2),
        "loss": scores(*loss),
        "gain": scores(*gain),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(db.engine(cfg.db), "ml ref", summary)
    return summary
