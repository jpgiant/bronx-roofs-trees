import numpy as np
import pytest

from rooftree import cli, grid


def test_grid_tiles_snapped_and_cover():
    tiles = grid.grid_tiles((1010, 2020, 1990, 2600), 500)
    xs = sorted({t["bounds"][0] for t in tiles})
    ys = sorted({t["bounds"][1] for t in tiles})
    assert xs == [1000, 1500]
    assert ys == [2000, 2500]
    assert tiles[0]["tile_id"] == "e0001000_n0002000"


def test_bounds_str_with_srs():
    assert grid.bounds_str((1, 2, 3, 4)) == "([1, 3], [2, 4])"
    assert grid.bounds_str((1, 2, 3, 4), "EPSG:6538").endswith("/EPSG:6538")


def test_buffered():
    assert grid.buffered((0, 0, 10, 10), 2) == (-2, -2, 12, 12)


def test_reprojection_srs_horizontal_only():
    src = {"horizontal": 6347, "vertical": 5703, "wkt": "WKT"}
    assert grid.reprojection_srs(6538, src) == ("EPSG:6347", "EPSG:6538")


def test_reprojection_srs_without_epsg_keeps_vertical():
    src = {"horizontal": None, "vertical": 5703, "wkt": "WKT"}
    assert grid.reprojection_srs(6538, src) == ("WKT", "EPSG:6538+5703")


def _pipeline(n_files=2, outlier_k=8):
    return grid.tile_pipeline(
        [f"f{i}.copc.laz" for i in range(n_files)],
        (0, 0, 500, 500),
        (-20, -20, 520, 520),
        {"ground": "g.tif", "surface": "s.tif", "multi": "m.tif"},
        crs=6538,
        in_srs="EPSG:6347+5703",
        out_srs="EPSG:6538+5703",
        resolution=0.5,
        outlier_k=outlier_k,
        outlier_mult=3.0,
    )


def test_tile_pipeline_readers_and_writers():
    stages = _pipeline()
    readers = [s for s in stages if s["type"] == "readers.copc"]
    writers = [s for s in stages if s["type"] == "writers.gdal"]
    assert len(readers) == 2
    assert readers[0]["bounds"].endswith("/EPSG:6538")
    assert {w["filename"] for w in writers} == {"g.tif", "s.tif", "m.tif"}
    # writers clip to the core tile, not the read buffer
    assert all(w["bounds"] == "([0, 500], [0, 500])" for w in writers)
    merge = next(s for s in stages if s["type"] == "filters.merge")
    assert merge["inputs"] == ["r0", "r1"]


def test_tile_pipeline_is_linear_with_ground_last():
    stages = _pipeline()
    after_merge = stages[[s["type"] for s in stages].index("filters.merge") + 1 :]
    # no branching after the merge, so every writer runs
    assert not any("inputs" in s or "tag" in s for s in after_merge)
    assert stages[-1]["filename"] == "g.tif"
    assert stages[-2] == {"type": "filters.range", "limits": "Classification[2:2]"}


def test_tile_pipeline_keeps_land_classes_only():
    rng = next(s for s in _pipeline() if s["type"] == "filters.range")
    for c in (1, 2, 10, 17):
        assert f"Classification[{c}:{c}]" in rng["limits"]
    for c in (7, 9, 18, 40, 41, 45):
        assert f"[{c}:{c}]" not in rng["limits"]


def test_tile_pipeline_class_filter_before_outlier():
    types = [s["type"] for s in _pipeline()]
    assert types.index("filters.range") < types.index("filters.reprojection")
    assert types.index("filters.range") < types.index("filters.outlier")
    drop7 = [s for s in _pipeline() if s.get("limits") == "Classification![7:7]"]
    assert len(drop7) == 1


def test_tile_pipeline_outlier_optional():
    assert any(s["type"] == "filters.outlier" for s in _pipeline())
    assert not any(s["type"] == "filters.outlier" for s in _pipeline(outlier_k=0))


def test_ndsm_clips_negative_and_keeps_nan():
    dsm = np.array([10.0, 4.0, np.nan], dtype="float32")
    dtm = np.array([5.0, 5.0, 5.0], dtype="float32")
    out = grid.ndsm(dsm, dtm)
    assert out[0] == 5 and out[1] == 0 and np.isnan(out[2])


def test_canopy_mask_rules():
    h = np.array([5.0, 5.0, 5.0, 1.0, np.nan])
    share = np.array([0.5, 0.1, 0.5, 0.5, 0.5])
    bld = np.array([False, False, True, False, False])
    out = grid.canopy_mask(h, share, bld, 2.0, 0.2)
    # tall + multi-return + outside footprint only
    assert out.tolist() == [True, False, False, False, False]


def test_smooth_share_ignores_empty_cells():
    a = np.full((3, 3), np.nan)
    a[1, 1] = 0.6
    a[0, 0] = 0.0
    out = grid.smooth_share(a)
    assert out[1, 1] == pytest.approx(0.3)


def test_despike_removes_single_cell_spike():
    dsm = np.full((5, 5), 10.0, dtype="float32")
    dsm[2, 2] = 30.0
    out = grid.despike(dsm, 3.0)
    assert out[2, 2] == pytest.approx(10.0)
    assert grid.despike(dsm, 0)[2, 2] == 30.0


def test_despike_keeps_flat_roof_and_nan_edges():
    dsm = np.full((5, 5), np.nan, dtype="float32")
    dsm[1:4, 1:4] = 12.0  # 3x3 roof surrounded by empty cells
    out = grid.despike(dsm, 3.0)
    assert np.allclose(out[1:4, 1:4], 12.0)
    assert np.isnan(out[0, 0])


def test_roughness_flat_deck_vs_crown():
    h = np.zeros((20, 20))
    h[5:15, 2:8] = 6.0  # flat deck on open ground
    rng = np.random.default_rng(0)
    h[5:15, 12:18] = 8.0 + rng.normal(0, 1.5, (10, 6))  # uneven crown
    r = grid.roughness(h, 2.0)
    # deck edges ignore the drop to the ground
    assert np.nanmax(r[5:15, 2:8]) < 0.01
    assert np.nanmedian(r[7:13, 14:16]) > 0.4
    assert np.isnan(r[0, 0])


def test_grow_by_disk():
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    g = grid.grow(m, 2)
    assert g[4, 6] and g[2, 4] and not g[2, 2]
    assert grid.grow(m, 0) is m


def test_clean_canopy_drops_lines_and_small_patches():
    m = np.zeros((30, 30), bool)
    m[2, :] = True  # 1-cell line
    m[10:12, :] = True  # 2-cell line
    m[20:22, 2:4] = True  # 4-cell patch
    m[18:28, 15:25] = True  # 100-cell crown
    out = grid.clean_canopy(m, 16)
    assert not out[2].any() and not out[10:12].any()
    assert out[18:28, 15:25].all()
    assert out.sum() == 100


def test_clean_canopy_min_patch():
    m = np.zeros((20, 20), bool)
    m[2:5, 2:5] = True  # 9 cells
    m[10:16, 10:16] = True  # 36 cells
    out = grid.clean_canopy(m, 16)
    assert not out[2:5, 2:5].any() and out[10:16, 10:16].all()


def test_clean_canopy_rescues_small_patch_near_tree():
    m = np.zeros((20, 20), bool)
    m[2:5, 2:5] = True  # 9 cells, has a tree point
    m[10:13, 10:13] = True  # 9 cells, no tree point
    rescue = np.zeros_like(m)
    rescue[3, 3] = True
    out = grid.clean_canopy(m, 16, rescue)
    assert out[2:5, 2:5].all() and not out[10:13, 10:13].any()


def test_remove_thin_drops_cable_keeps_crown():
    h = np.full((30, 30), 10.0)
    h[5, :] = 40.0  # 1-cell cable over 10 m crowns
    h[15:25, 10:20] = 30.0  # 5 m wide crown
    out = grid.remove_thin(h, 5, 5.0)
    assert np.allclose(out[5], 10.0)
    assert np.allclose(out[15:25, 10:20], 30.0)
    assert grid.remove_thin(h, 1, 5.0) is h


def test_cli_grid_subcommands():
    p = cli.build_parser()
    assert p.parse_args(["grid", "tiles", "--limit", "4"]).limit == 4
    assert p.parse_args(["grid", "mosaic", "--keep-work"]).keep_work
    assert p.parse_args(["grid", "mosaic", "--reuse-fill"]).reuse_fill
    with pytest.raises(SystemExit):
        p.parse_args(["grid"])
