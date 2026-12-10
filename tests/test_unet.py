import numpy as np
import pytest

from rooftree import cli, unet
from rooftree.config import Unet, load_settings
from rooftree.ml import IGNORE


def test_grid_offsets_cover_block():
    assert unet.grid_offsets(1000, 256, 4) == [0, 248, 496, 744]
    assert unet.grid_offsets(200, 256, 4) == [0]


def test_band_stats_skip_nodata():
    a = np.zeros((4, 2, 2), "uint8")
    a[:, 0, 0] = 10
    a[:, 0, 1] = 30
    mean, std = unet.band_stats([a])
    assert mean == pytest.approx([20.0] * 4)
    assert std == pytest.approx([10.0] * 4)


def test_normalise_zeroes_nodata():
    a = np.full((4, 2, 2), 20, "uint8")
    a[:, 1, 1] = 0
    x = unet.normalise(a, [10] * 4, [5] * 4)
    assert x[0, 0, 0] == pytest.approx(2.0) and x[0, 1, 1] == 0.0


def test_augment_keeps_pairs_aligned():
    rng = np.random.default_rng(0)
    x = np.zeros((4, 8, 8), "float32")
    y = np.zeros((8, 8), "uint8")
    x[:, 0, 0] = 1.0
    y[0, 0] = 1
    for _ in range(10):
        xa, ya = unet.augment(x, y, rng, 0.0)
        assert np.array_equal(xa[0] == 1.0, ya == 1)


def test_threshold_and_counts():
    vals = np.array([10, 20, 60, 80, 90])
    truth = np.array([0, 0, 1, 1, 0])
    h = unet.hist_counts(vals, truth, 101)
    assert unet.counts_at(h, 50) == (2, 1, 0)
    t = unet.best_threshold(h)
    assert 21 <= t <= 60  # first cut that keeps both canopy cells and drops 10 and 20


def test_ndvi_bins():
    img = np.zeros((4, 1, 3), "uint8")
    img[0] = [[100, 50, 0]]  # red
    img[3] = [[100, 150, 0]]  # NIR
    assert unet.ndvi_bins(img).tolist() == [[100, 150, 100]]


def test_chip_pads_small_blocks():
    blocks = [{"img": np.ones((4, 100, 120), "uint8"), "lab": np.ones((100, 120), "uint8")}]
    x, y = unet._chip(blocks, (0, 0, 0), 128, [0] * 4, [1] * 4)
    assert x.shape == (4, 128, 128) and y.shape == (128, 128)
    assert y[110, 0] == IGNORE and y[0, 0] == 1


def test_settings_and_cli():
    s = load_settings()
    assert s.unet.chip_px % 32 == 0
    with pytest.raises(ValueError):
        Unet(chip_px=250)
    p = cli.build_parser()
    a = p.parse_args(["ml", "train", "--epochs", "2", "--batch", "4"])
    assert a.epochs == 2 and a.batch == 4 and a.func is cli.cmd_ml_train
    assert p.parse_args(["ml", "predict", "--year", "2022"]).func is cli.cmd_ml_predict
    assert p.parse_args(["ml", "evaluate"]).func is cli.cmd_ml_evaluate


def test_share_threshold_matches_reference_share():
    h = np.zeros((2, 101), "int64")
    h[0, 20] = 60  # not canopy, low prob
    h[0, 50] = 10  # not canopy, mid prob
    h[1, 50] = 5
    h[1, 80] = 25  # reference share 30%; called share 40% at t<=50, 25% at t<=80
    t = unet.share_threshold(h)
    assert 51 <= t <= 80
    assert h[:, t:].sum() / h.sum() == pytest.approx(0.25)


def test_pick_threshold_methods():
    h = np.zeros((2, 101), "int64")
    h[0, 10], h[1, 90] = 50, 50
    assert unet.pick_threshold(h, h, "share_landcover") in range(11, 91)
    with pytest.raises(ValueError):
        unet.pick_threshold(h, h, "other")


def test_sensor_aug_keeps_shape_and_alignment():
    from rooftree.config import SensorAug

    a = SensorAug(blur_p=1.0, resample_p=1.0, noise_p=0.0)
    rng = np.random.default_rng(1)
    x = np.zeros((4, 64, 64), "float32")
    y = np.zeros((64, 64), "uint8")
    x[:, 20:40, 20:40] = 3.0
    y[20:40, 20:40] = 1
    for _ in range(5):
        xa, ya = unet.augment(x, y, rng, 0.1, a)
        assert xa.shape == x.shape and xa.dtype == np.float32
        # bright square stays where the label is
        assert xa[0][ya == 1].mean() > xa[0][ya == 0].mean() + 1.0


def test_model_stem_uses_tag():
    cfg = load_settings()
    assert unet.model_stem(cfg).startswith(f"unet_{cfg.ml.train_year}")
