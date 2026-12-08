import numpy as np
import pytest
from affine import Affine

from rooftree import cli, trees
from rooftree.config import Trees, load_settings

P = Trees().model_dump()
RES = 0.5


def two_hills(dist_px=24):
    """CHM with two crowns, 15 m and 12 m, dist_px apart; canopy where >= 2 m."""
    r, c = np.mgrid[0:60, 0:80]
    a = 15 * np.exp(-((r - 30) ** 2 + (c - 20) ** 2) / 72)
    b = 12 * np.exp(-((r - 30) ** 2 + (c - 20 - dist_px) ** 2) / 72)
    h = np.maximum(a, b)
    return np.where(h >= 2, h, 0).astype("float32")


def test_window_radius():
    r = trees.window_radius(np.array([0.0, 6.0, 25.0]), P)
    assert r == pytest.approx([2.0, 2.96, 6.0])


def test_two_tops_found():
    chm = two_hills()
    rows, cols, _ = trees.find_tops(chm, RES, P)
    got = sorted(zip(rows.tolist(), cols.tolist(), strict=True), key=lambda t: t[1])
    assert len(got) == 2
    assert abs(got[0][0] - 30) <= 1 and abs(got[0][1] - 20) <= 1
    assert abs(got[1][0] - 30) <= 1 and abs(got[1][1] - 44) <= 1


def test_plateau_gives_one_top():
    chm = np.zeros((30, 30), "float32")
    chm[10:20, 10:20] = 8.0
    rows, _, _ = trees.find_tops(chm, RES, P)
    assert len(rows) == 1


def test_low_shrub_is_not_a_tree():
    chm = np.zeros((30, 30), "float32")
    chm[12:18, 12:18] = 2.5
    rows, _, _ = trees.find_tops(chm, RES, P)
    assert len(rows) == 0


def test_crowns_split_and_cover_canopy():
    chm = two_hills()
    rows, cols, sm = trees.find_tops(chm, RES, P)
    lab = trees.grow_crowns(chm, sm, rows, cols)
    assert set(np.unique(lab)) == {0, 1, 2}
    assert (lab > 0).sum() == (chm > 0).sum()
    # the border sits between the two tops
    border = np.nonzero(lab[30] == 2)[0].min()
    assert 20 < border < 44


def test_crown_polygons_area():
    lab = np.zeros((10, 10), np.int32)
    lab[1:4, 1:5] = 1
    lab[6:9, 6:8] = 2
    polys = trees.crown_polygons(lab, np.array([1, 2]), Affine(RES, 0, 0, 0, -RES, 10))
    assert polys[1].area == pytest.approx(12 * RES**2)
    assert polys[2].area == pytest.approx(6 * RES**2)


def test_street_tree_filter():
    where, notes = trees.street_tree_filter({"tpstructure", "planteddate"}, "2017-05-01")
    assert "tpstructure ILIKE 'Full'" in where and "2017-05-01" in where
    assert len(notes) == 2
    assert trees.street_tree_filter(set(), "2017-05-01") == ("TRUE", [])


def test_trees_settings():
    assert load_settings().trees.match_m == 3.0
    with pytest.raises(ValueError):
        Trees(min_height_m=0)


def test_cli_trees():
    a = cli.build_parser().parse_args(["trees", "--stats-only"])
    assert a.stats_only and not a.restart and a.limit is None
