import numpy as np
import pytest

from rooftree import cli, export, shade
from rooftree.config import Web, load_settings


def test_color_table_alpha():
    t = export.color_table([1, 2], ["#000000", "#ffffff"], [100, 200]).splitlines()
    assert "1 0 0 0 100" in t and "2 255 255 255 200" in t
    with pytest.raises(ValueError):
        export.color_table([1, 2], ["#000000", "#ffffff"], [100])


def test_shifted():
    a = np.arange(9, dtype="float32").reshape(3, 3)
    s = shade.shifted(a, 1, 0)
    assert s[0, 0] == 3 and np.isneginf(s[2, 0])
    s = shade.shifted(a, 0, -1)
    assert s[0, 1] == 0 and np.isneginf(s[0, 0])


def test_shadow_south_of_wall():
    # 10 m wall in row 20; sun due south at 45 degrees shades about 9 cells north of it
    surf = np.zeros((40, 5), dtype="float32")
    surf[20, :] = 10
    steps = np.arange(1, 30, 1.0)
    m = shade.shadow_mask(surf, 1.0, 180.0, 45.0, steps, 0.3)
    assert m[19, 2] and m[11, 2]
    assert not m[8, 2]
    assert not m[25, 2]


def test_classify_tree_vs_building():
    dsm = np.zeros((30, 3), dtype="float32")
    dsm[20, :] = 8  # tree
    no_trees = np.zeros_like(dsm)
    steps = np.arange(1, 20, 1.0)
    c = shade.classify(dsm, no_trees, 1.0, 180.0, 45.0, steps, 0.3)
    assert c[17, 1] == shade.TREE and c[25, 1] == shade.SUN
    dsm[0, 0] = -np.inf
    assert shade.classify(dsm, no_trees, 1.0, 180.0, 45.0, steps, 0.3)[0, 0] == shade.OUT


def test_max_reach():
    assert shade.max_reach(45, 60, 250) == pytest.approx(60)
    assert shade.max_reach(5, 60, 250) == 250


def test_zoom_res():
    assert export.zoom_res(0) == pytest.approx(156543.034, rel=1e-6)
    assert export.zoom_res(16) == pytest.approx(2.388657, rel=1e-6)


def test_overview_levels():
    assert export.overview_levels(11, 16) == [2, 4, 8, 16, 32]
    assert export.overview_levels(16, 16) == []


def test_color_table_steps():
    t = export.color_table([2, 10], ["#ff0000", "#00ff00"]).splitlines()
    assert t[0] == "nv 0 0 0 0"
    assert "1.99 0 0 0 0" in t
    assert "2 255 0 0 255" in t and "9.99 255 0 0 255" in t
    assert "10 0 255 0 255" in t and "1000 0 255 0 255" in t
    with pytest.raises(ValueError):
        export.color_table([2, 10], ["#ff0000"])


def test_square():
    assert export.square(100, 200, 50) == (75, 175, 125, 225)


def test_web_settings():
    w = load_settings().web
    assert w.vector_minzoom <= w.vector_maxzoom
    assert len(w.canopy_breaks_m) == len(w.canopy_colors)
    assert w.building_minzoom < w.vector_minzoom
    with pytest.raises(ValueError):
        Web(canopy_breaks_m=[10, 2], canopy_colors=["#000000", "#ffffff"])
    with pytest.raises(ValueError):
        Web(building_minzoom=15, vector_minzoom=15)


def test_export_steps_match():
    assert cli.EXPORT_STEPS == export.STEPS == list(export.STEP_FUNCS)


def test_cli_export_only():
    a = cli.build_parser().parse_args(["export", "--only", "roofs", "tracts"])
    assert a.only == ["roofs", "tracts"]
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["export", "--only", "nope"])
