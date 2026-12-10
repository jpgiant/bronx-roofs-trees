import pytest

from rooftree import cli, export
from rooftree.config import Web, load_settings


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
