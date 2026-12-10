"""U-Net canopy model on NAIP: train, predict, evaluate.

`train`: chips cut from the train blocks (random positions) and the val blocks
(fixed grid); best checkpoint by val IoU.
`predict`: canopy probability for one NAIP year, window by window with a margin.
`evaluate`: threshold picked on val blocks, scores on test blocks against the LiDAR
labels and the NYC 2017 land cover, with an NDVI threshold as baseline.

torch and segmentation-models-pytorch are imported inside the functions that need them.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from rooftree.config import Settings
from rooftree.grid import log_run
from rooftree.ml import IGNORE, landcover_path, ml_dir, naip_path, scores

PROB_NODATA = 255  # probability rasters store 0-100 percent
NDVI_BINS = 201  # NDVI -1..1 in steps of 0.01


# --- pure helpers ----------------------------------------------------------


def grid_offsets(size: int, chip: int, n: int) -> list[int]:
    """n evenly spaced chip offsets covering 0..size (overlap when n * chip > size)."""
    if size <= chip:
        return [0]
    return sorted({int(round(v)) for v in np.linspace(0, size - chip, n)})


def labelled_share(lab: np.ndarray) -> float:
    return float((lab != IGNORE).mean()) if lab.size else 0.0


def band_stats(arrays: list[np.ndarray]) -> tuple[list[float], list[float]]:
    """Per-band mean and std over cells with image data (any band > 0)."""
    n = arrays[0].shape[0]
    s = np.zeros(n)
    s2 = np.zeros(n)
    cnt = 0
    for a in arrays:
        ok = (a > 0).any(axis=0)
        v = a[:, ok].astype("float64")
        s += v.sum(axis=1)
        s2 += (v**2).sum(axis=1)
        cnt += v.shape[1]
    mean = s / max(cnt, 1)
    std = np.sqrt(np.maximum(s2 / max(cnt, 1) - mean**2, 1e-6))
    return mean.tolist(), std.tolist()


def normalise(img: np.ndarray, mean, std) -> np.ndarray:
    """uint8 bands -> float32 z-scores; cells without data set to 0."""
    x = (img.astype("float32") - np.asarray(mean, "float32")[:, None, None]) / np.asarray(
        std, "float32"
    )[:, None, None]
    x[:, ~(img > 0).any(axis=0)] = 0.0
    return x


def sensor_aug(x: np.ndarray, rng, a) -> np.ndarray:
    """Camera differences on a (bands, h, w) chip: blur, sharpen, coarser pixels, noise."""
    from scipy import ndimage

    if a.blur_p > 0 and rng.random() < a.blur_p:
        sig = rng.uniform(0.3, a.blur_sigma_max)
        x = ndimage.gaussian_filter(x, sigma=(0, sig, sig))
    elif a.sharpen_p > 0 and rng.random() < a.sharpen_p:
        amt = rng.uniform(0.2, a.sharpen_max)
        x = x + amt * (x - ndimage.gaussian_filter(x, sigma=(0, 1.0, 1.0)))
    if a.resample_p > 0 and rng.random() < a.resample_p:
        # down to a coarser pixel and back to the chip grid
        f = rng.uniform(1.1, a.resample_max)
        h, w = x.shape[1:]
        small = ndimage.zoom(x, (1, 1 / f, 1 / f), order=1)
        x = ndimage.zoom(small, (1, h / small.shape[1], w / small.shape[2]), order=1)
    if a.noise_p > 0 and rng.random() < a.noise_p:
        x = x + rng.normal(0, a.noise_sd, size=x.shape)
    return x


def augment(x: np.ndarray, y: np.ndarray, rng, jitter: float, sensor=None):
    """Random flips, 90 degree turns, per-band gain/offset and optional sensor changes."""
    k = int(rng.integers(4))
    x = np.rot90(x, k, axes=(1, 2))
    y = np.rot90(y, k)
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
        y = y[:, ::-1]
    if jitter > 0:
        gain = rng.uniform(1 - jitter, 1 + jitter, size=(x.shape[0], 1, 1))
        offset = rng.uniform(-jitter, jitter, size=(x.shape[0], 1, 1))
        x = x * gain + offset
    if sensor is not None and sensor.enabled:
        x = sensor_aug(np.ascontiguousarray(x, dtype="float32"), rng, sensor)
    return np.ascontiguousarray(x, dtype="float32"), np.ascontiguousarray(y)


def hist_counts(values: np.ndarray, truth: np.ndarray, bins: int) -> np.ndarray:
    """(2, bins) counts of integer-binned values for truth 0 and truth 1."""
    out = np.zeros((2, bins), dtype=np.int64)
    for t in (0, 1):
        out[t] = np.bincount(values[truth == t], minlength=bins)[:bins]
    return out


def counts_at(hist: np.ndarray, t: int) -> tuple[int, int, int]:
    """tp, fp, fn when bins >= t are called canopy."""
    tp = int(hist[1, t:].sum())
    fp = int(hist[0, t:].sum())
    fn = int(hist[1, :t].sum())
    return tp, fp, fn


def best_threshold(hist: np.ndarray) -> int:
    """Bin index with the highest IoU."""
    best, best_iou = 0, -1.0
    for t in range(1, hist.shape[1]):
        tp, fp, fn = counts_at(hist, t)
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        if iou > best_iou:
            best, best_iou = t, iou
    return best


def share_threshold(hist: np.ndarray) -> int:
    """Bin index whose canopy share (bins >= t) is closest to the reference share."""
    n = hist.sum()
    if n == 0:
        raise ValueError("empty histogram")
    target = hist[1].sum() / n
    called = np.cumsum(hist.sum(axis=0)[::-1])[::-1] / n
    return int(np.argmin(np.abs(called[1:] - target))) + 1


def pick_threshold(hist_labels: np.ndarray, hist_lc: np.ndarray, method: str) -> int:
    if method == "iou_labels":
        return best_threshold(hist_labels)
    if method == "share_landcover":
        return share_threshold(hist_lc)
    raise ValueError(f"unknown threshold method: {method}")


def ndvi_bins(img: np.ndarray) -> np.ndarray:
    """NDVI from red (band 1) and NIR (band 4) as integer bins 0..200."""
    red = img[0].astype("float32")
    nir = img[3].astype("float32")
    v = (nir - red) / np.maximum(nir + red, 1.0)
    return np.clip(np.round((v + 1) * 100), 0, NDVI_BINS - 1).astype(np.int64)


# --- shared --------------------------------------------------------------


def model_dir(cfg: Settings) -> Path:
    return ml_dir(cfg) / "models"


def model_stem(cfg: Settings) -> str:
    tag = cfg.unet.model_tag
    return f"unet_{cfg.ml.train_year}" + (f"_{tag}" if tag else "")


def model_path(cfg: Settings) -> Path:
    return model_dir(cfg) / f"{model_stem(cfg)}.pt"


def meta_path(cfg: Settings) -> Path:
    return model_dir(cfg) / f"{model_stem(cfg)}.json"


def prob_path(cfg: Settings, year: int) -> Path:
    return ml_dir(cfg) / f"canopy_{year}_prob.tif"


def canopy_path(cfg: Settings, year: int) -> Path:
    return ml_dir(cfg) / f"canopy_{year}.tif"


def _device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    print("warning: no CUDA GPU found; running on CPU (slow)")
    return torch.device("cpu")


def _build(cfg: Settings, weights: str | None):
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=cfg.unet.encoder,
        encoder_weights=weights,
        in_channels=4,
        classes=1,
    )


def _load(cfg: Settings, device):
    import torch

    p = model_path(cfg)
    if not p.exists():
        raise RuntimeError(f"missing {p}; run `rooftree ml train`")
    ck = torch.load(p, map_location=device, weights_only=True)
    model = _build(cfg, None)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def _read_meta(cfg: Settings) -> dict:
    p = meta_path(cfg)
    return json.loads(p.read_text()) if p.exists() else {}


def _write_meta(cfg: Settings, **kw) -> None:
    meta = {**_read_meta(cfg), **kw}
    meta_path(cfg).write_text(json.dumps(meta, indent=2))


def year_threshold(meta: dict, year: int) -> int | None:
    """Threshold (percent) for one year: calibrated value if stored, else the val pick."""
    return meta.get("year_thresholds", {}).get(str(year), meta.get("threshold"))


def read_blocks(cfg: Settings, eng, splits=("train", "val", "test")):
    """Image and label arrays of each block, read whole into memory."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import from_bounds

    q = "SELECT block_id, split, geom FROM ml.blocks ORDER BY block_id"
    blocks = gpd.read_postgis(q, eng, geom_col="geom")
    blocks = blocks[blocks["split"].isin(splits)]
    if blocks.empty:
        raise RuntimeError("ml.blocks is empty; run `rooftree ml labels`")
    naip = naip_path(cfg, cfg.ml.train_year)
    labels = ml_dir(cfg) / f"labels_{cfg.ml.train_year}.tif"
    for p in (naip, labels):
        if not p.exists():
            raise RuntimeError(f"missing {p}; run `rooftree ml naip` / `rooftree ml labels`")
    out = []
    with rasterio.open(naip) as img, rasterio.open(labels) as lab:
        if img.transform != lab.transform or img.shape != lab.shape:
            raise RuntimeError("NAIP and label grids differ; rerun `rooftree ml labels`")
        for r in blocks.itertuples():
            w = from_bounds(*r.geom.bounds, transform=img.transform).round_offsets()
            w = w.round_lengths()
            out.append(
                {
                    "block_id": r.block_id,
                    "split": r.split,
                    "window": w,
                    "geom": r.geom,
                    "img": img.read(window=w, boundless=True, fill_value=0),
                    "lab": lab.read(1, window=w, boundless=True, fill_value=IGNORE),
                }
            )
    return out


def _chip_grid(blocks, chip: int, per_side: int, min_lab: float):
    """Fixed chip positions in each block, skipping chips with few labelled cells."""
    out = []
    for i, b in enumerate(blocks):
        h, w = b["lab"].shape
        for r in grid_offsets(h, chip, per_side):
            for c in grid_offsets(w, chip, per_side):
                if labelled_share(b["lab"][r : r + chip, c : c + chip]) >= min_lab:
                    out.append((i, r, c))
    return out


def _random_chip(blocks, weights, chip: int, min_lab: float, rng, tries: int = 20):
    """A random chip position inside one block, picked by labelled-cell weight."""
    for _ in range(tries):
        i = int(rng.choice(len(blocks), p=weights))
        h, w = blocks[i]["lab"].shape
        r = int(rng.integers(0, max(1, h - chip + 1)))
        c = int(rng.integers(0, max(1, w - chip + 1)))
        if labelled_share(blocks[i]["lab"][r : r + chip, c : c + chip]) >= min_lab:
            return i, r, c
    return i, r, c


def _chip(blocks, pos, chip: int, mean, std):
    i, r, c = pos
    img = blocks[i]["img"][:, r : r + chip, c : c + chip]
    lab = blocks[i]["lab"][r : r + chip, c : c + chip]
    # edge blocks can be smaller than a chip; pad with no-data / ignore
    if img.shape[1:] != (chip, chip):
        pi = np.zeros((img.shape[0], chip, chip), img.dtype)
        pl = np.full((chip, chip), IGNORE, lab.dtype)
        pi[:, : img.shape[1], : img.shape[2]] = img
        pl[: lab.shape[0], : lab.shape[1]] = lab
        img, lab = pi, pl
    return normalise(img, mean, std), lab


# --- train ----------------------------------------------------------------


def train(cfg: Settings, epochs: int | None = None, batch: int | None = None) -> dict:
    """Train the U-Net on train blocks; keep the best checkpoint by val IoU."""
    import segmentation_models_pytorch as smp
    import torch

    from rooftree import db

    t0 = time.time()
    u = cfg.unet
    epochs = epochs or u.epochs
    batch = batch or u.batch
    eng = db.engine(cfg.db)
    rng = np.random.default_rng(u.seed)
    torch.manual_seed(u.seed)
    device = _device()

    blocks = read_blocks(cfg, eng, ("train", "val"))
    tr = [b for b in blocks if b["split"] == "train"]
    va = [b for b in blocks if b["split"] == "val"]
    mean, std = band_stats([b["img"] for b in tr])
    n_lab = np.array([(b["lab"] != IGNORE).sum() for b in tr], dtype="float64")
    weights = n_lab / n_lab.sum()
    val_pos = _chip_grid(va, u.chip_px, u.eval_chips_per_side, u.chip_min_labelled)
    print(f"  {len(tr)} train blocks, {len(va)} val blocks ({len(val_pos)} val chips), {device}")

    model = _build(cfg, u.encoder_weights or None).to(device)
    bce = smp.losses.SoftBCEWithLogitsLoss(ignore_index=IGNORE)
    dice = smp.losses.DiceLoss(mode="binary", from_logits=True, ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=u.lr, weight_decay=u.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    out = model_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_name(out.stem + "_log.csv")
    steps = max(1, u.chips_per_epoch // batch)
    best, best_epoch, stale = -1.0, 0, 0
    with open(log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "lr", "train_loss", "val_loss", "val_iou", "val_f1", "minutes"])
        for ep in range(1, epochs + 1):
            model.train()
            tl = 0.0
            for _ in range(steps):
                xs, ys = [], []
                for _ in range(batch):
                    pos = _random_chip(tr, weights, u.chip_px, u.chip_min_labelled, rng)
                    x, y = _chip(tr, pos, u.chip_px, mean, std)
                    x, y = augment(x, y, rng, u.jitter, cfg.sensor_aug)
                    xs.append(x)
                    ys.append(y)
                x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
                y = torch.from_numpy(np.stack(ys)[:, None].astype("float32")).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x)
                loss = bce(logits.float(), y) + dice(logits.float(), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tl += loss.item()
            sched.step()

            # validation at threshold 0.5 on the fixed val chips
            model.eval()
            vl, tp, fp, fn = 0.0, 0, 0, 0
            with torch.no_grad():
                for k in range(0, len(val_pos), batch):
                    pairs = [_chip(va, p, u.chip_px, mean, std) for p in val_pos[k : k + batch]]
                    x = torch.from_numpy(np.stack([p[0] for p in pairs])).to(device)
                    yl = np.stack([p[1] for p in pairs])
                    y = torch.from_numpy(yl[:, None].astype("float32")).to(device)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        logits = model(x)
                    vl += float(bce(logits.float(), y) + dice(logits.float(), y)) * len(pairs)
                    pred = (logits[:, 0] > 0).cpu().numpy()
                    ok = yl != IGNORE
                    t = yl == 1
                    tp += int((pred & t & ok).sum())
                    fp += int((pred & ~t & ok).sum())
                    fn += int((~pred & t & ok).sum())
            s = scores(tp, fp, fn)
            vl /= max(len(val_pos), 1)
            mins = round((time.time() - t0) / 60, 1)
            w.writerow([ep, f"{sched.get_last_lr()[0]:.2e}", round(tl / steps, 4),
                        round(vl, 4), s["iou"], s["f1"], mins])
            f.flush()
            mark = ""
            if (s["iou"] or 0) > best:
                best, best_epoch, stale = s["iou"] or 0, ep, 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "encoder": u.encoder,
                        "mean": mean,
                        "std": std,
                        "chip_px": u.chip_px,
                        "train_year": cfg.ml.train_year,
                        "sensor_aug": cfg.sensor_aug.enabled,
                        "epoch": ep,
                        "val_iou": best,
                    },
                    out,
                )
                mark = " *"
            else:
                stale += 1
            print(
                f"  epoch {ep}/{epochs}: train loss {tl / steps:.3f}, val loss {vl:.3f}, "
                f"val IoU {s['iou']}%, F1 {s['f1']}% ({mins} min){mark}"
            )
            if stale >= u.patience:
                print(f"  no better val IoU for {u.patience} epochs; stopping")
                break

    _write_meta(cfg, epoch=best_epoch, val_iou_at_05=best, mean=mean, std=std)
    summary = {
        "device": str(device),
        "train_blocks": len(tr),
        "val_blocks": len(va),
        "epochs_run": ep,
        "best_epoch": best_epoch,
        "val_iou": best,
        "model": str(out),
        "log": str(log),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "ml train", {**cfg.unet.model_dump(), "sensor_aug": cfg.sensor_aug.model_dump(),
                              **summary})
    return summary


# --- predict --------------------------------------------------------------


def predict(cfg: Settings, year: int | None = None) -> dict:
    """Canopy probability (0-100) for one NAIP year; a 1/0 map too once a threshold exists."""
    import geopandas as gpd
    import rasterio
    import torch
    from rasterio.features import rasterize
    from rasterio.windows import Window

    from rooftree import db
    from rooftree.ml import _blocks, _cog

    t0 = time.time()
    u = cfg.unet
    year = year or cfg.ml.train_year
    eng = db.engine(cfg.db)
    device = _device()
    model, ck = _load(cfg, device)
    mean, std = ck["mean"], ck["std"]
    thr = year_threshold(_read_meta(cfg), year)
    amp = device.type == "cuda"

    src_path = naip_path(cfg, year)
    if not src_path.exists():
        raise RuntimeError(f"missing {src_path}; run `rooftree ml naip --year {year}`")
    boundary = gpd.read_postgis("SELECT geom FROM raw.boundary", eng, geom_col="geom")
    work = ml_dir(cfg) / "work"
    work.mkdir(parents=True, exist_ok=True)
    tmp_p = work / f"canopy_{year}_prob.tif"
    tmp_c = work / f"canopy_{year}.tif"
    B, M = u.predict_block_px, u.predict_margin_px
    canopy = valid = 0
    with rasterio.open(src_path) as img:
        geoms = list(boundary.to_crs(img.crs).geometry)
        prof = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": img.width,
            "height": img.height,
            "crs": img.crs,
            "transform": img.transform,
            "nodata": PROB_NODATA,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "BIGTIFF": "IF_SAFER",
        }
        outs = [rasterio.open(tmp_p, "w", **prof)]
        if thr is not None:
            outs.append(rasterio.open(tmp_c, "w", **{**prof, "nodata": IGNORE}))
        try:
            wins = list(_blocks((img.height, img.width), B))
            for n, win in enumerate(wins, 1):
                h, w = int(win.height), int(win.width)
                inside = rasterize(
                    geoms, (h, w), transform=img.window_transform(win), dtype="uint8"
                ) == 1
                prob = np.full((h, w), PROB_NODATA, dtype="uint8")
                if inside.any():
                    # fixed-size input: window plus margin, padded with no-data
                    big = Window(win.col_off - M, win.row_off - M, B + 2 * M, B + 2 * M)
                    a = img.read(window=big, boundless=True, fill_value=0)
                    x = torch.from_numpy(normalise(a, mean, std)[None]).to(device)
                    with torch.no_grad(), torch.autocast(
                        device.type, dtype=torch.float16, enabled=amp
                    ):
                        p = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
                    p = p[M : M + h, M : M + w]
                    ok = inside & (a[:, M : M + h, M : M + w] > 0).any(axis=0)
                    prob[ok] = np.round(100 * p[ok]).astype("uint8")
                outs[0].write(prob, 1, window=win)
                if thr is not None:
                    c = np.full((h, w), IGNORE, dtype="uint8")
                    ok = prob != PROB_NODATA
                    c[ok] = (prob[ok] >= thr).astype("uint8")
                    outs[1].write(c, 1, window=win)
                    canopy += int((c == 1).sum())
                    valid += int(ok.sum())
                if n % 20 == 0 or n == len(wins):
                    print(f"  predict {year}: {n}/{len(wins)} windows")
        finally:
            for o in outs:
                o.close()
    _cog(tmp_p, prob_path(cfg, year), "AVERAGE")
    tmp_p.unlink()
    summary = {
        "year": year,
        "prob_file": str(prob_path(cfg, year)),
        "threshold": None if thr is None else thr / 100,
    }
    if thr is not None:
        _cog(tmp_c, canopy_path(cfg, year))
        tmp_c.unlink()
        summary["canopy_file"] = str(canopy_path(cfg, year))
        summary["canopy_pct"] = round(100 * canopy / valid, 1) if valid else None
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    log_run(eng, "ml predict", summary)
    return summary


# --- evaluate -------------------------------------------------------------


def _landcover_share(lc, bounds, shape, transform, crs) -> np.ndarray:
    """Land cover canopy share (0-1, NaN = no data) on a target window grid."""
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import from_bounds

    from rooftree.ml import _padded

    nod = lc.nodata if lc.nodata is not None else 0
    lb = transform_bounds(crs, lc.crs, *bounds)
    lw = _padded(from_bounds(*lb, transform=lc.transform).round_offsets().round_lengths(), 4)
    c = lc.read(1, window=lw, boundless=True, fill_value=nod)
    src = np.where(c == nod, np.nan, (c == 1).astype("float32")).astype("float32")
    out = np.full(shape, np.nan, dtype="float32")
    reproject(
        src,
        out,
        src_transform=lc.window_transform(lw),
        src_crs=lc.crs,
        dst_transform=transform,
        dst_crs=crs,
        resampling=Resampling.average,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return out


def evaluate(cfg: Settings) -> dict:
    """Pick thresholds on val blocks; score U-Net, NDVI and LiDAR labels on test blocks."""
    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import bounds as win_bounds
    from sqlalchemy import text

    from rooftree import db

    t0 = time.time()
    year = cfg.ml.train_year
    eng = db.engine(cfg.db)
    pp = prob_path(cfg, year)
    lcp = landcover_path(cfg)
    for p in (pp, lcp):
        if not p.exists():
            raise RuntimeError(
                f"missing {p}; run `rooftree ml predict` / `rooftree ingest --only landcover`"
            )
    blocks = read_blocks(cfg, eng, ("val", "test"))
    boundary = gpd.read_postgis("SELECT geom FROM raw.boundary", eng, geom_col="geom")

    # histograms: [split][model][reference] -> (2, bins)
    H = {
        s: {
            m: {r: np.zeros((2, nb), np.int64) for r in ("labels", "landcover")}
            for m, nb in (("unet", 101), ("ndvi", NDVI_BINS))
        }
        for s in ("val", "test")
    }
    lab_vs_lc = [0, 0, 0]  # tp, fp, fn of the LiDAR labels against the land cover
    with rasterio.open(pp) as prob_src, rasterio.open(lcp) as lc:
        geoms = list(boundary.to_crs(prob_src.crs).geometry)
        for b in blocks:
            w = b["window"]
            tr = prob_src.window_transform(w)
            shape = b["lab"].shape
            prob = prob_src.read(1, window=w, boundless=True, fill_value=PROB_NODATA)
            inside = rasterize(geoms, shape, transform=tr, dtype="uint8") == 1
            has_img = (b["img"] > 0).any(axis=0) & (prob != PROB_NODATA) & inside
            lab = b["lab"]
            nd = ndvi_bins(b["img"])
            pr = np.minimum(prob, 100).astype(np.int64)
            s = b["split"]

            ok = has_img & (lab != IGNORE)
            H[s]["unet"]["labels"] += hist_counts(pr[ok], lab[ok], 101)
            H[s]["ndvi"]["labels"] += hist_counts(nd[ok], lab[ok], NDVI_BINS)
            bounds = win_bounds(w, prob_src.transform)
            share = _landcover_share(lc, bounds, shape, tr, prob_src.crs)
            lc_ok = has_img & np.isfinite(share)
            ref = (np.nan_to_num(share) >= 0.5).astype("uint8")
            H[s]["unet"]["landcover"] += hist_counts(pr[lc_ok], ref[lc_ok], 101)
            H[s]["ndvi"]["landcover"] += hist_counts(nd[lc_ok], ref[lc_ok], NDVI_BINS)
            if s == "test":
                both = lc_ok & (lab != IGNORE)
                ours, theirs = lab[both] == 1, ref[both] == 1
                lab_vs_lc[0] += int((ours & theirs).sum())
                lab_vs_lc[1] += int((ours & ~theirs).sum())
                lab_vs_lc[2] += int((~ours & theirs).sum())

    method = cfg.unet.threshold_method
    thr = {
        m: pick_threshold(H["val"][m]["labels"], H["val"][m]["landcover"], method)
        for m in ("unet", "ndvi")
    }
    rows = []
    for m in ("unet", "ndvi"):
        for r in ("labels", "landcover"):
            tp, fp, fn = counts_at(H["test"][m][r], thr[m])
            cut = thr[m] / 100 if m == "unet" else round(thr[m] / 100 - 1, 2)
            rows.append({"model": m, "reference": r, "threshold": cut,
                         "cells": int(H["test"][m][r].sum()), **scores(tp, fp, fn)})
    tp, fp, fn = lab_vs_lc
    rows.append({"model": "lidar_labels", "reference": "landcover", "threshold": None,
                 "cells": tp + fp + fn, **scores(tp, fp, fn)})
    with eng.begin() as con:
        con.execute(text("DELETE FROM results.ml_scores WHERE split = 'test'"))
        con.execute(
            text(
                "INSERT INTO results.ml_scores (model, reference, split, threshold, cells, "
                "iou_pct, precision_pct, recall_pct, f1_pct) VALUES (:model, :reference, 'test', :threshold, "
                ":cells, :iou, :precision, :recall, :f1)"
            ),
            rows,
        )
    # apply-year thresholds were matched to the old training threshold
    stale = sorted(_read_meta(cfg).get("year_thresholds", {}))
    _write_meta(
        cfg,
        threshold=thr["unet"],
        threshold_method=method,
        ndvi_threshold=round(thr["ndvi"] / 100 - 1, 2),
        year_thresholds={},
    )
    canopy = canopy_from_prob(cfg, year)
    summary = {
        "val_blocks": sum(b["split"] == "val" for b in blocks),
        "test_blocks": sum(b["split"] == "test" for b in blocks),
        "threshold": thr["unet"] / 100,
        "threshold_method": method,
        "ndvi_threshold": round(thr["ndvi"] / 100 - 1, 2),
        "stale_years": stale,
        "scores": rows,
        "canopy_file": canopy["file"],
        "canopy_pct": canopy["canopy_pct"],
        "minutes": round((time.time() - t0) / 60, 1),
    }
    log_run(eng, "ml evaluate", summary)
    return summary


def canopy_from_prob(cfg: Settings, year: int) -> dict:
    """1/0 canopy map from a probability raster and the threshold for that year."""
    import rasterio

    from rooftree.ml import _blocks, _cog

    thr = year_threshold(_read_meta(cfg), year)
    if thr is None:
        raise RuntimeError("no threshold yet; run `rooftree ml evaluate`")
    src_p = prob_path(cfg, year)
    tmp = ml_dir(cfg) / "work" / f"canopy_{year}.tif"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    canopy = valid = 0
    with rasterio.open(src_p) as src:
        prof = {**src.profile, "driver": "GTiff", "nodata": IGNORE, "tiled": True,
                "blockxsize": 512, "blockysize": 512, "compress": "deflate"}
        with rasterio.open(tmp, "w", **prof) as out:
            for win in _blocks(src.shape, 2048):
                p = src.read(1, window=win)
                c = np.full(p.shape, IGNORE, dtype="uint8")
                ok = p != PROB_NODATA
                c[ok] = (p[ok] >= thr).astype("uint8")
                out.write(c, 1, window=win)
                canopy += int((c == 1).sum())
                valid += int(ok.sum())
    _cog(tmp, canopy_path(cfg, year))
    tmp.unlink()
    return {
        "file": str(canopy_path(cfg, year)),
        "canopy_pct": round(100 * canopy / valid, 1) if valid else None,
        "threshold": thr / 100,
    }

