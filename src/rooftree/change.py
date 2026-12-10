"""Canopy change between the training year and the apply year, from the U-Net maps.

`change`: the same clean-up on both maps (small holes filled, small patches dropped),
canopy per tract for both years, a change class raster (1 m) and canopy share change
(10 m); a noise floor from stable areas (forest interior lost, open interior gained).
`points`: random check points per change class for marking in QGIS, then their scores.
`ref`: both maps against the 2021 NYC land cover and its 2017-2021 canopy change.
`crowns`: share of each LiDAR crown mapped as canopy in both years; removed / thinned.
`crowns-tune`: crown rules picked on val blocks against the reference, scored on test blocks.
`crown-check`: random removed crowns for marking in QGIS, then their precision.
`calibrate`: apply-year threshold that keeps canopy around street trees standing in
both years the same size as in the training year (crown edges included).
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


def match_threshold(h0: np.ndarray, thr0: int, h1: np.ndarray, factor: float = 1.0) -> int:
    """Threshold (0-100) on h1 whose canopy share is closest to h0's share at thr0 x factor."""
    n0, n1 = h0.sum(), h1.sum()
    if n0 == 0 or n1 == 0:
        raise ValueError("empty histogram")
    target = factor * h0[thr0:].sum() / n0
    share1 = np.cumsum(h1[::-1])[::-1] / n1  # share >= t for t = 0..100
    return int(np.argmin(np.abs(share1 - target)))


def share_at(h: np.ndarray, t: int) -> float:
    n = h.sum()
    return round(100 * h[t:].sum() / n, 1) if n else None


def crown_status(s0, s1, seen_min: float, removed_max: float, thinned_ratio: float,
                 strict=None, area=None, height=None):
    """not_seen / removed / possible / thinned / kept per crown from its canopy share.

    strict: (min_area, min_height, seen_min, removed_max); crowns flagged by the loose
    rule that also pass it are 'removed', the rest 'possible'. Without it, all 'removed'.
    """
    s0, s1 = np.asarray(s0, float), np.asarray(s1, float)
    out = np.full(s0.shape, "kept", dtype=object)
    out[s1 < thinned_ratio * s0] = "thinned"
    loose = s1 <= removed_max
    if strict is None:
        out[loose] = "removed"
    else:
        a_min, h_min, seen_s, rem_s = strict
        a = np.asarray(area, float)
        h = np.nan_to_num(np.asarray(height, float))
        sure = (a >= a_min) & (h >= h_min) & (s0 >= seen_s) & (s1 <= rem_s)
        out[loose] = "possible"
        out[sure] = "removed"  # strict share limit can be looser than the loose one
    out[~(s0 >= seen_min)] = "not_seen"
    return out


def crown_counts(df, min_area: float, min_height: float, seen_min: float,
                 removed_max: float) -> tuple[int, int, int]:
    """tp, fp, fn of 'removed' against reference loss (share >= 0.5) under one rule set."""
    m = (df["area_m2"] >= min_area) & (df["height_m"].fillna(0) >= min_height)
    m &= df["share0"] >= seen_min
    d = df[m]
    rem = d["share1"] <= removed_max
    lost = d["ref_loss_share"].fillna(0) >= 0.5
    return int((rem & lost).sum()), int((rem & ~lost).sum()), int((~rem & lost).sum())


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


def _ref_shares(ds, tests, win_b, shape, tr, crs):
    """Share of each code test per target cell (NaN = no data), from one read."""
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import from_bounds

    from rooftree.ml import _padded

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


def compare_ref(cfg: Settings) -> dict:
    """Apply-year map vs 2021 land cover canopy; change map vs 2017-2021 canopy change."""
    import rasterio
    from rasterio.windows import bounds as win_bounds

    from rooftree import db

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
            (can,) = _ref_shares(lc, [lambda a: a == c.ref_canopy_class], b, cl.shape, tr, cs.crs)
            # cells outside 2017 and 2021 canopy may be no data in the change reference
            lo, ga = _ref_shares(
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


# --- calibration ------------------------------------------------------------


def calibrate(cfg: Settings, year: int | None = None, reset: bool = False) -> dict:
    """Apply-year threshold matched on discs around street trees present in both years.

    Points split in two halves: threshold from half A, share gap checked on half B.
    """
    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import bounds as win_bounds
    from sqlalchemy import text

    from rooftree import db
    from rooftree.trees import street_tree_filter
    from rooftree.unet import _read_meta, _write_meta, canopy_from_prob, prob_path, year_threshold

    t0 = time.time()
    c = cfg.change
    y0 = cfg.ml.train_year
    y1 = year or cfg.ml.apply_year
    if y1 == y0:
        raise RuntimeError(f"{y0} is the training year; nothing to calibrate")
    meta = _read_meta(cfg)
    thr0 = meta.get("threshold")
    if thr0 is None:
        raise RuntimeError("no threshold yet; run `rooftree ml evaluate`")
    yt = dict(meta.get("year_thresholds", {}))
    if reset:
        yt.pop(str(y1), None)
        _write_meta(cfg, year_thresholds=yt)
        out = canopy_from_prob(cfg, y1)
        return {"year": y1, "reset": True, "threshold": thr0 / 100,
                "canopy_pct": out["canopy_pct"], "canopy_file": out["file"]}

    p0, p1 = prob_path(cfg, y0), prob_path(cfg, y1)
    for p in (p0, p1):
        if not p.exists():
            raise RuntimeError(f"missing {p}; run `rooftree ml predict --year`")
    eng = db.engine(cfg.db)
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
    where, notes = street_tree_filter(cols, cfg.trees.survey_date)
    pts = gpd.read_postgis(
        f"SELECT p.geom FROM raw.trees p, (SELECT ST_Union(geom) AS geom FROM raw.boundary) b "
        f"WHERE ST_Intersects(p.geom, b.geom) AND {where}",
        eng,
        geom_col="geom",
    )
    if pts.empty:
        raise RuntimeError("no street-tree points; run `rooftree ingest --only trees`")
    rng = np.random.default_rng(c.seed)
    pts["half"] = np.where(rng.random(len(pts)) < 0.5, 1, 2).astype("uint8")

    hist = {(y, h): np.zeros(101, dtype="int64") for y in (y0, y1) for h in (1, 2)}
    with rasterio.open(p0) as a0, rasterio.open(p1) as a1:
        if a0.transform != a1.transform or a0.shape != a1.shape:
            raise RuntimeError(f"{p0.name} and {p1.name} are on different grids")
        discs = pts.to_crs(a0.crs)
        discs["geom"] = discs.geometry.buffer(c.calib_radius_m)
        discs = discs.set_geometry("geom")
        for win in _blocks(a0.shape, 2048):
            x0, y0b, x1, y1b = win_bounds(win, a0.transform)
            sub = discs.cx[x0:x1, y0b:y1b]
            if sub.empty:
                continue
            h, w = int(win.height), int(win.width)
            half = rasterize(
                zip(sub.geometry, sub["half"]), (h, w),
                transform=a0.window_transform(win), fill=0, dtype="uint8",
            )
            q0, q1 = a0.read(1, window=win), a1.read(1, window=win)
            ok = (half > 0) & (q0 <= 100) & (q1 <= 100)
            for k in (1, 2):
                m = ok & (half == k)
                hist[(y0, k)] += np.bincount(q0[m], minlength=101)[:101]
                hist[(y1, k)] += np.bincount(q1[m], minlength=101)[:101]
        cell = abs(a0.transform.a) ** 2

    factor = 1 + c.calib_growth_pct / 100
    thr1 = match_threshold(hist[(y0, 1)], thr0, hist[(y1, 1)], factor)
    old1 = year_threshold(meta, y1)
    both0, both1 = hist[(y0, 1)] + hist[(y0, 2)], hist[(y1, 1)] + hist[(y1, 2)]
    yt[str(y1)] = thr1
    _write_meta(cfg, year_thresholds=yt)
    out = canopy_from_prob(cfg, y1)
    summary = {
        "year": y1,
        "filters": notes,
        "points": len(pts),
        "radius_m": c.calib_radius_m,
        "disc_km2": round(int(both0.sum()) * cell / 1e6, 2),
        "growth_pct": c.calib_growth_pct,
        "threshold_train": thr0 / 100,
        "threshold_before": None if old1 is None else old1 / 100,
        "threshold": thr1 / 100,
        "disc_canopy_train_pct": share_at(both0, thr0),
        "disc_canopy_before_pct": share_at(both1, old1),
        "disc_canopy_after_pct": share_at(both1, thr1),
        "holdout_train_pct": share_at(hist[(y0, 2)], thr0),
        "holdout_after_pct": share_at(hist[(y1, 2)], thr1),
        "canopy_pct": out["canopy_pct"],
        "canopy_file": out["file"],
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "ml calibrate", summary)
    return summary


# --- crowns -----------------------------------------------------------------


def crown_change(cfg: Settings, ref: bool = False) -> dict:
    """Per LiDAR crown: canopy share in both U-Net maps; with ref, TNC 2017-2021 loss share."""
    import geopandas as gpd
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import bounds as win_bounds
    from shapely.geometry import box
    from sqlalchemy import text

    from rooftree import db

    t0 = time.time()
    c = cfg.change
    y0, y1 = cfg.ml.train_year, cfg.ml.apply_year
    eng = db.engine(cfg.db)
    p0, p1 = canopy_path(cfg, y0), canopy_path(cfg, y1)
    ch_p = ref_dir(cfg) / "bronx_canopychange_2017_2021.tif"
    for p in (p0, p1) + ((ch_p,) if ref else ()):
        if not p.exists():
            raise RuntimeError(f"missing {p}")
    crowns = gpd.read_postgis(
        "SELECT tree_id, height_m, area_m2, geom FROM geom.crowns "
        f"WHERE area_m2 >= {float(c.crown_min_area_m2)} "
        f"AND coalesce(height_m, 0) >= {float(c.crown_min_height_m)} ORDER BY tree_id",
        eng,
        geom_col="geom",
    )
    if crowns.empty:
        raise RuntimeError("geom.crowns is empty; run `rooftree trees`")
    n = len(crowns)
    cells = np.zeros(n + 1)
    hit0 = np.zeros(n + 1)
    hit1 = np.zeros(n + 1)
    ref_loss = np.zeros(n + 1)
    ref_cells = np.zeros(n + 1)
    block = 512 if ref else 2048  # reference is 6 in cells
    with rasterio.open(p0) as a0, rasterio.open(p1) as a1:
        if a0.transform != a1.transform or a0.shape != a1.shape:
            raise RuntimeError(f"{p0.name} and {p1.name} are on different grids")
        g = crowns.to_crs(a0.crs)
        ch = rasterio.open(ch_p) if ref else None
        try:
            wins = list(_blocks(a0.shape, block))
            for k, win in enumerate(wins, 1):
                b = win_bounds(win, a0.transform)
                hits = g.sindex.query(box(*b))
                if not len(hits):
                    continue
                tr = a0.window_transform(win)
                shape = (int(win.height), int(win.width))
                ids = rasterize(
                    ((g.geometry.iloc[i], i + 1) for i in hits),
                    out_shape=shape, transform=tr, fill=0, dtype="int32",
                )
                m0, m1 = a0.read(1, window=win), a1.read(1, window=win)
                ok = (ids > 0) & (m0 != IGNORE) & (m1 != IGNORE)
                cells += np.bincount(ids[ok], minlength=n + 1)
                hit0 += np.bincount(ids[ok & (m0 == 1)], minlength=n + 1)
                hit1 += np.bincount(ids[ok & (m1 == 1)], minlength=n + 1)
                if ch is not None:
                    (lo,) = _ref_shares(ch, [lambda a: a == c.ref_loss_code], b, shape, tr, a0.crs)
                    lo = np.nan_to_num(lo)
                    ref_loss += np.bincount(ids[ok], weights=lo[ok], minlength=n + 1)
                    ref_cells += np.bincount(ids[ok], minlength=n + 1)
                if k % 200 == 0 or k == len(wins):
                    print(f"  crowns: {k}/{len(wins)} blocks")
        finally:
            if ch is not None:
                ch.close()
        cell = abs(a0.transform.a) ** 2

    has = cells[1:] > 0
    s0 = np.where(has, hit0[1:] / np.maximum(cells[1:], 1), np.nan)
    s1 = np.where(has, hit1[1:] / np.maximum(cells[1:], 1), np.nan)
    df = pd.DataFrame(
        {
            "tree_id": crowns["tree_id"].astype(str),
            "year0": y0,
            "year1": y1,
            "height_m": crowns["height_m"],
            "area_m2": crowns["area_m2"],
            "share0": s0,
            "share1": s1,
            "status": crown_status(
                s0, s1, c.crown_seen_min, c.crown_removed_max, c.crown_thinned_ratio,
                strict=(c.crown_strict_min_area_m2, c.crown_strict_min_height_m,
                        c.crown_strict_seen_min, c.crown_strict_removed_max),
                area=crowns["area_m2"].to_numpy(), height=crowns["height_m"].to_numpy(),
            ),
        }
    )
    if ref:
        df["ref_loss_share"] = np.where(
            ref_cells[1:] > 0, ref_loss[1:] / np.maximum(ref_cells[1:], 1), np.nan
        )
    else:
        df["ref_loss_share"] = np.nan
    df = df[has].copy()
    with eng.begin() as con:
        con.execute(text("TRUNCATE results.crown_change"))
    df.to_sql("crown_change", eng, schema="results", if_exists="append", index=False)

    counts = df["status"].value_counts().to_dict()
    area = df.groupby("status")["area_m2"].sum().to_dict()
    names = ("kept", "thinned", "possible", "removed", "not_seen")
    summary = {
        "years": [y0, y1],
        "crowns": int(len(df)),
        "status": {k: int(counts.get(k, 0)) for k in names},
        "km2": {k: round(area.get(k, 0.0) / 1e6, 3) for k in ("thinned", "possible", "removed")},
    }
    if ref:
        seen = df[df["status"] != "not_seen"]
        rl = seen["ref_loss_share"].fillna(0) >= 0.5

        def pct(a, b):
            return round(100 * a / b, 1) if b else None

        def pr(sel):
            return {"crowns": int(sel.sum()),
                    "precision": pct(int((sel & rl).sum()), int(sel.sum())),
                    "recall": pct(int((sel & rl).sum()), int(rl.sum()))}

        st = seen["status"]
        summary["ref"] = {
            "ref_lost_crowns": int(rl.sum()),
            "removed": pr(st == "removed"),
            "possible": pr(st == "possible"),
            "removed_or_possible": pr(st.isin(["removed", "possible"])),
            "any_flag": pr(st.isin(["removed", "possible", "thinned"])),
            "kept_ref_lost_pct": pct(int(((st == "kept") & rl).sum()), int((st == "kept").sum())),
        }
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    log_run(eng, "ml crowns", summary)
    return summary


def _crown_splits(eng):
    import pandas as pd

    q = (
        "SELECT c.tree_id, c.height_m, c.area_m2, c.share0, c.share1, c.ref_loss_share, b.split "
        "FROM results.crown_change c JOIN geom.crowns g USING (tree_id) "
        "JOIN ml.blocks b ON ST_Intersects(b.geom, ST_PointOnSurface(g.geom)) "
        "WHERE b.split IN ('val', 'test')"
    )
    df = pd.read_sql(q, eng)
    if df.empty or df["ref_loss_share"].isna().all():
        raise RuntimeError("no reference shares; run `rooftree ml crowns --ref` first")
    return df


def tune_crowns(cfg: Settings) -> dict:
    """Grid of crown rules: best F1 on val blocks, then the same rules on test blocks."""
    from itertools import product

    from rooftree import db

    t0 = time.time()
    c = cfg.change
    eng = db.engine(cfg.db)
    df = _crown_splits(eng)
    va, te = df[df["split"] == "val"], df[df["split"] == "test"]
    current = (c.crown_min_area_m2, c.crown_min_height_m, c.crown_seen_min, c.crown_removed_max)
    grid = list(product(c.tune_min_area_m2, c.tune_min_height_m, c.tune_seen_min,
                        c.tune_removed_max))
    rows = []
    for g in grid:
        rows.append((scores(*crown_counts(va, *g))["f1"] or 0.0, g))
    rows.sort(key=lambda r: r[0], reverse=True)
    best = rows[0][1]
    keys = ("min_area_m2", "min_height_m", "seen_min", "removed_max")

    def report(d, g):
        tp, fp, fn = crown_counts(d, *g)
        return {"removed": tp + fp, "ref_lost": tp + fn, **scores(tp, fp, fn)}

    # reference-lost crowns left out by the size / height filter
    lost_all = te["ref_loss_share"].fillna(0) >= 0.5
    kept_in = (te["area_m2"] >= best[0]) & (te["height_m"].fillna(0) >= best[1])
    summary = {
        "val_crowns": int(len(va)),
        "test_crowns": int(len(te)),
        "combinations": len(grid),
        "current": dict(zip(keys, current, strict=True)),
        "best": dict(zip(keys, best, strict=True)),
        "top5_val_f1": [{"f1": f, **dict(zip(keys, g, strict=True))} for f, g in rows[:5]],
        "val_current": report(va, current),
        "val_best": report(va, best),
        "test_current": report(te, current),
        "test_best": report(te, best),
        "test_ref_lost_outside_filter_pct": round(
            100 * int((lost_all & ~kept_in).sum()) / max(int(lost_all.sum()), 1), 1
        ),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "ml crowns-tune", summary)
    return summary


def crown_check_path(cfg: Settings) -> Path:
    return ml_dir(cfg) / f"crown_check_{cfg.ml.apply_year}.gpkg"


def make_crown_check(cfg: Settings) -> dict:
    """Random removed and possibly removed crowns for marking in QGIS (existing file kept)."""
    import geopandas as gpd
    import pandas as pd

    from rooftree import db

    out = crown_check_path(cfg)
    if out.exists():
        raise RuntimeError(f"{out} exists (marks may be in it); delete it to draw new crowns")
    eng = db.engine(cfg.db)
    g = gpd.read_postgis(
        "SELECT tree_id, status, share0, share1, height_m, area_m2, geom "
        "FROM results.crown_change_map WHERE status IN ('removed', 'possible') ORDER BY tree_id",
        eng,
        geom_col="geom",
    )
    if g.empty:
        raise RuntimeError("no removed crowns; run `rooftree ml crowns`")
    per = cfg.change.crown_check_n
    parts, totals = [], {}
    for lvl in ("removed", "possible"):
        d = g[g["status"] == lvl]
        totals[lvl] = int(len(d))
        if len(d):
            parts.append(d.sample(n=min(per, len(d)), random_state=cfg.change.seed))
    # mixed order so the level is not guessed while marking
    s = pd.concat(parts).sample(frac=1, random_state=cfg.change.seed).reset_index(drop=True)
    s = gpd.GeoDataFrame(s, geometry="geom", crs=g.crs)
    s.insert(0, "cid", range(1, len(s) + 1))
    # filled in by hand: 1 tree gone in the apply year, 0 still there; empty when unsure
    s["truth"] = pd_na_int(len(s))
    s.to_file(out, layer="crowns", driver="GPKG")
    return {"file": str(out), "crowns": int(len(s)), "per_level": per, "totals": totals}


def score_crown_check(cfg: Settings) -> dict:
    """Precision of each level from the hand marks."""
    import geopandas as gpd

    p = crown_check_path(cfg)
    if not p.exists():
        raise RuntimeError(f"missing {p}; run `rooftree ml crown-check`")
    g = gpd.read_file(p, layer="crowns")
    m = g[g["truth"].notna()]
    if m.empty:
        raise RuntimeError("no marks yet: fill the truth column in QGIS (1 gone, 0 still there)")

    def prec(t):
        n = len(t)
        if not n:
            return {"marked": 0, "gone": 0, "precision": None, "margin_95": None}
        p_hat = float(t.mean())
        half = 1.96 * (p_hat * (1 - p_hat) / n) ** 0.5
        return {"marked": n, "gone": int(t.sum()), "precision": round(100 * p_hat, 1),
                "margin_95": round(100 * half, 1)}

    t = m["truth"].astype(int)
    out = {"crowns": int(len(g)), "all": prec(t)}
    for lvl in ("removed", "possible"):
        out[lvl] = prec(t[(m["status"] == lvl).values])
    return out
