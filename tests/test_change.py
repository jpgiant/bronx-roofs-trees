import numpy as np
import pytest

from rooftree import change, cli
from rooftree.config import load_settings
from rooftree.ml import IGNORE


def test_small_parts_keeps_edge_parts():
    m = np.zeros((10, 10), bool)
    m[4:6, 4:6] = True  # 4 cells, inside
    m[0, 0:3] = True  # 3 cells, touches the edge
    s = change.small_parts(m, 5)
    assert s[4, 4] and not s[0, 0]
    assert s.sum() == 4


def test_clean_fills_holes_and_drops_specks():
    can = np.zeros((20, 20), bool)
    can[2:18, 2:18] = True
    can[9:11, 9:11] = False  # 4-cell gap between crowns
    can[0, 19] = False
    speck = np.zeros_like(can)
    valid = np.ones_like(can)
    out = change.clean(can, valid, hole_px=10, patch_px=5)
    assert out[9, 9] and out[10, 10]
    can2 = speck.copy()
    can2[10, 10] = True  # 1-cell speck in the open
    assert not change.clean(can2, valid, hole_px=10, patch_px=5)[10, 10]


def test_change_classes_drop_small_changes():
    c0 = np.zeros((12, 12), bool)
    c1 = np.zeros((12, 12), bool)
    c0[2:8, 2:8] = True  # 36 cells lost
    c1[10, 10] = True  # 1 cell gained
    valid = np.ones_like(c0)
    valid[0, 0] = False
    cls = change.change_classes(c0, c1, valid, min_px=10)
    assert cls[3, 3] == change.LOST
    assert cls[10, 10] == change.NONE
    assert cls[0, 0] == IGNORE


def test_interior_distance():
    m = np.zeros((40, 40), bool)
    m[5:35, 5:35] = True
    inner = change.interior(m, 10)
    assert inner[20, 20] and not inner[6, 20]


def test_share_change_points():
    c0 = np.zeros((10, 10), bool)
    c1 = np.zeros((10, 10), bool)
    c1[:5] = True
    out = change.share_change(c0, c1, np.ones_like(c0), 10)
    assert out.shape == (1, 1) and out[0, 0] == 50
    out = change.share_change(c0, c1, np.zeros_like(c0), 10)
    assert out[0, 0] == change.SHARE_NODATA


def test_artefact_points():
    # 1% of 2017 canopy lost by noise on a tract with 50% canopy -> -0.5 points
    assert change.artefact_pts(50, 100, 0.01, 0.0) == pytest.approx(-0.5)
    assert change.artefact_pts(0, 0, 0.1, 0.1) == 0.0


def test_settings_and_cli():
    s = load_settings()
    assert s.change.hole_fill_m2 > 0 and s.sources.landcover_2021.startswith("https://zenodo")
    p = cli.build_parser()
    assert p.parse_args(["ml", "change"]).func is cli.cmd_ml_change
    a = p.parse_args(["ml", "points", "--score"])
    assert a.score and a.func is cli.cmd_ml_points
    assert p.parse_args(["ml", "ref"]).func is cli.cmd_ml_ref
    assert "canopy2021" in cli.INGEST_STEPS


def test_match_threshold_finds_equal_share():
    h0 = np.zeros(101, "int64")
    h0[[20, 60]] = [50, 50]  # half above 0.42
    h1 = np.zeros(101, "int64")
    h1[[20, 35, 60]] = [50, 20, 30]  # 30% above 0.42, 50% above 0.35
    assert change.match_threshold(h0, 42, h1) in range(21, 36)
    assert change.share_at(h1, change.match_threshold(h0, 42, h1)) == 50.0


def test_match_threshold_growth_factor():
    h0 = np.zeros(101, "int64")
    h0[[10, 50]] = [60, 40]
    h1 = h0.copy()
    assert change.match_threshold(h0, 42, h1) in range(11, 51)
    assert change.share_at(h1, change.match_threshold(h0, 42, h1, 2.0)) == 100.0


def test_year_threshold_prefers_calibrated():
    from rooftree.unet import year_threshold

    meta = {"threshold": 42, "year_thresholds": {"2022": 35}}
    assert year_threshold(meta, 2022) == 35
    assert year_threshold(meta, 2017) == 42
    assert year_threshold({}, 2022) is None


def test_crown_status_classes():
    s0 = [0.9, 0.9, 0.9, 0.2, 0.8]
    s1 = [0.85, 0.3, 0.05, 0.0, 0.5]
    out = change.crown_status(s0, s1, 0.5, 0.15, 0.5)
    assert list(out) == ["kept", "thinned", "removed", "not_seen", "kept"]


def test_crown_counts_rules():
    import pandas as pd

    df = pd.DataFrame({
        "area_m2": [50, 50, 12, 50],
        "height_m": [10, 10, 10, 2],
        "share0": [0.9, 0.9, 0.9, 0.9],
        "share1": [0.0, 0.1, 0.0, 0.0],
        "ref_loss_share": [0.8, 0.0, 0.0, 0.9],
    })
    assert change.crown_counts(df, 10, 0, 0.5, 0.15) == (2, 2, 0)
    assert change.crown_counts(df, 20, 4, 0.5, 0.05) == (1, 0, 0)


def test_crown_status_two_levels():
    s0 = [0.9, 0.9, 0.9, 0.9]
    s1 = [0.0, 0.0, 0.1, 0.0]
    area = [50, 12, 50, 50]
    height = [10, 10, 10, 5]
    out = change.crown_status(s0, s1, 0.5, 0.15, 0.5, strict=(30, 8, 0.7, 0.02),
                              area=area, height=height)
    assert list(out) == ["removed", "possible", "possible", "possible"]
