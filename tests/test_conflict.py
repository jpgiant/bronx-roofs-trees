import numpy as np
import pytest

from rooftree import cli, conflict
from rooftree.config import Conflict, load_settings

ARC = (4.3, 108.0, 252.0)


def test_tree_south_and_close_shades():
    # 10 m above the roof, 30 m away, due south
    assert conflict.can_shade([30.0], [10.0], [180.0], *ARC).tolist() == [True]


def test_tree_north_does_not_shade():
    assert conflict.can_shade([5.0], [10.0], [0.0], *ARC).tolist() == [False]
    assert conflict.can_shade([5.0], [10.0], [100.0], *ARC).tolist() == [False]


def test_reach_and_height():
    # reach = 4.3 x rise
    got = conflict.can_shade([43.0, 43.1, 5.0], [10.0, 10.0, -1.0], [200.0] * 3, *ARC)
    assert got.tolist() == [True, False, False]


def test_treetop_over_face_counts():
    assert conflict.can_shade([0.0], [3.0], [np.nan], *ARC).tolist() == [True]
    assert conflict.can_shade([0.0], [np.nan], [np.nan], *ARC).tolist() == [False]


def test_shade_weight():
    w = conflict.shade_weight([10.0, 20.0, 0.0], [10.0, 10.0, 5.0], [8.0, 8.0, 4.0])
    assert w == pytest.approx([0.8, 0.2, 20.0])


def test_main_shaders():
    key = ["a", "a", "a", "b", "b"]
    share = [0.6, 0.3, 0.1, 0.2, 0.2]
    got = conflict.main_shaders(key, share, 0.25)
    # largest per face, any >= 0.25, ties all kept
    assert got.tolist() == [True, True, False, True, True]


def test_gap_test_detects_clear_gap():
    rng = np.random.default_rng(0)
    canopy = rng.uniform(0.05, 0.2, 100)
    high = np.arange(100) < 50
    removed = np.where(high, 600, 400) * canopy + rng.normal(0, 2, 100)
    g = conflict.gap_test(removed, canopy, high, n=2000, seed=1)
    assert g["rate_high"] == pytest.approx(600, rel=0.05)
    assert g["p"] < 0.01
    assert g["ci95"][0] > 1


def test_gap_test_no_gap():
    canopy = np.random.default_rng(0).uniform(0.05, 0.2, 100)
    g = conflict.gap_test(500 * canopy, canopy, np.arange(100) < 50, n=2000, seed=1)
    assert g["p"] > 0.05
    assert g["ci95"][0] <= 1 <= g["ci95"][1]


def test_conflict_settings():
    c = load_settings().conflict
    assert (c.conflict_loss_pct, c.severe_loss_pct, c.shadow_factor) == (10.0, 20.0, 4.3)
    assert (c.arc_from_deg, c.arc_to_deg) == (108.0, 252.0)
    with pytest.raises(ValueError):
        Conflict(conflict_loss_pct=25, severe_loss_pct=20)
    with pytest.raises(ValueError):
        Conflict(arc_from_deg=252, arc_to_deg=108)


def test_cli_conflict():
    a = cli.build_parser().parse_args(["conflict"])
    assert a.func is cli.cmd_conflict
