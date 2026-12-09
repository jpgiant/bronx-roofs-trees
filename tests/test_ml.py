import numpy as np
import pytest

from rooftree import cli, ml
from rooftree.config import Ml, load_settings
from rooftree.ingest import landcover_members


def test_edge_ring_covers_both_sides_of_the_edge():
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    ring = ml.edge_ring(m, 2)
    assert ring[5, 10] and ring[3, 10]  # on the edge and just outside
    assert not ring[10, 10]  # roof interior
    assert not ring[0, 0]  # far away


def test_label_array_rules():
    share = np.array([0.0, 0.4, 0.5, 0.9, np.nan, 0.9])
    valid = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    ignore = np.array([False, False, False, False, False, True])
    out = ml.label_array(share, valid, ignore, 0.5, 0.5)
    assert out.tolist() == [0, 0, 1, 1, ml.IGNORE, ml.IGNORE]


def test_block_grid_aligned():
    blocks = ml.block_grid((1500.0, 200.0, 3100.0, 900.0), 1000)
    ids = [b["block_id"] for b in blocks]
    assert ids == ["1_0", "2_0", "3_0"]
    assert blocks[0]["geom"].bounds == (1000.0, 0.0, 2000.0, 1000.0)


def test_assign_splits_shares_and_strata():
    share = np.linspace(0, 1, 100)
    s = ml.assign_splits(share, [0.7, 0.15, 0.15], 5, 42)
    assert s.count("train") == 70 and s.count("val") == 15 and s.count("test") == 15
    # every canopy stratum has test blocks
    for g in np.array_split(np.arange(100), 5):
        assert any(s[i] == "test" for i in g)
    assert s == ml.assign_splits(share, [0.7, 0.15, 0.15], 5, 42)


def test_scores():
    s = ml.scores(tp=60, fp=20, fn=20)
    assert s["iou"] == 60.0 and s["precision"] == 75.0 and s["recall"] == 75.0
    assert s["f1"] == 75.0
    assert ml.scores(0, 0, 0)["iou"] is None


def test_landcover_members():
    names = ["Land_Cover/NYC_2017_LiDAR_LandCover.img", "Land_Cover/NYC_2017_LiDAR_LandCover.ige",
             "Land_Cover/readme.pdf"]
    members, main = landcover_members(names)
    assert main.endswith(".img") and len(members) == 2
    grid = ["lc/landcover/hdr.adf", "lc/landcover/w001001.adf", "lc/x.xml"]
    members, main = landcover_members(grid)
    assert main == "lc/landcover" and len(members) == 2
    with pytest.raises(RuntimeError):
        landcover_members(["a.pdf"])


def test_settings_have_ml():
    s = load_settings()
    assert s.ml.train_year == 2017 and sum(s.ml.splits) == pytest.approx(1)
    with pytest.raises(ValueError):
        Ml(splits=[0.5, 0.2, 0.2])


def test_cli_ml_commands():
    p = cli.build_parser()
    a = p.parse_args(["ml", "naip", "--year", "2022", "--workers", "2"])
    assert a.year == 2022 and a.func is cli.cmd_ml_naip
    assert p.parse_args(["ml", "labels"]).func is cli.cmd_ml_labels
    assert p.parse_args(["ml", "lc-check"]).func is cli.cmd_ml_lc_check
