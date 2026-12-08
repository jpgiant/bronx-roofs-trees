import math

import numpy as np
import pytest

from rooftree import cli, roofs
from rooftree.config import Roofs, load_settings


def test_fit_plane_exact():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 10, 50) + 300000, rng.uniform(0, 10, 50) + 80000
    z = 0.2 * x - 0.1 * y + 5
    a, b, _, rmse = roofs.fit_plane(np.column_stack([x, y, z]))
    assert a == pytest.approx(0.2) and b == pytest.approx(-0.1)
    assert rmse < 1e-6


@pytest.mark.parametrize(
    "a,b,aspect",
    [(0.0, 0.5, 180.0), (0.0, -0.5, 0.0), (-0.5, 0.0, 90.0), (0.5, 0.0, 270.0)],
)
def test_slope_aspect_directions(a, b, aspect):
    slope, asp = roofs.slope_aspect(a, b, 5.0)
    assert slope == pytest.approx(math.degrees(math.atan(0.5)))
    assert asp == pytest.approx(aspect)


def test_flat_roof_has_no_aspect():
    slope, asp = roofs.slope_aspect(0.02, 0.01, 5.0)
    assert slope < 5 and asp is None


def test_roof_cells_filters():
    inside = np.ones((2, 3), bool)
    inside[0, 0] = False
    dsm = np.full((2, 3), 20.0)
    dsm[1, 2] = np.nan
    height = np.full((2, 3), 10.0)
    height[0, 1] = 1.0  # below threshold
    share = np.full((2, 3), np.nan)
    share[1, 0] = 0.8  # tree over the roof
    ok = roofs.roof_cells(inside, dsm, height, share, 2.0, 0.5)
    assert ok.tolist() == [[False, False, True], [False, True, False]]


def test_face_polygon_area():
    from affine import Affine

    m = np.zeros((4, 4), bool)
    m[1:3, 0:3] = True
    m[3, 3] = True  # separate cell
    g = roofs.face_polygon(m, Affine(0.5, 0, 1000, 0, -0.5, 2000))
    assert g.geom_type == "MultiPolygon" and len(g.geoms) == 2
    assert g.area == pytest.approx(7 * 0.25)


def gable_roof():
    """20 x 20 cells, ridge running east-west, AC unit on the south face."""
    rows, cols = np.mgrid[0:20, 0:20]
    rows, cols = rows.ravel(), cols.ravel()
    x, y = 300000 + cols * 0.5, 80000 - rows * 0.5
    ridge_y = 80000 - 4.75
    z = 26 - 0.6 * np.abs(y - ridge_y)
    ac = (rows >= 14) & (rows <= 15) & (cols >= 3) & (cols <= 4)
    z = np.where(ac, z + 1.5, z)
    return np.column_stack([x, y, z]), rows, cols, ac


def test_segment_gable_roof():
    pytest.importorskip("open3d")
    xyz, rows, cols, ac = gable_roof()
    parts = roofs.segment_roof(xyz, rows, cols, dist=0.15, iters=1000, min_cells=20, max_faces=20)
    assert len(parts) == 2
    aspects = [roofs.slope_aspect(*roofs.fit_plane(xyz[p])[:2], 5.0)[1] for p in parts]
    assert any(min(a, 360 - a) < 1 for a in aspects)  # north face
    assert any(abs(a - 180) < 1 for a in aspects)  # south face
    used = np.concatenate(parts)
    assert not ac[used].any()


def test_segment_splits_separate_pieces():
    pytest.importorskip("open3d")
    rows, cols = np.mgrid[0:10, 0:30]
    keep = (cols < 10) | (cols >= 20)  # two flat roofs at one height, gap between
    rows, cols = rows[keep], cols[keep]
    xyz = np.column_stack([cols * 0.5, -rows * 0.5, np.full(rows.size, 15.0)])
    parts = roofs.segment_roof(xyz, rows, cols, dist=0.15, iters=200, min_cells=20, max_faces=20)
    assert sorted(len(p) for p in parts) == [100, 100]


def test_is_wide_drops_parapet_strip():
    strip = np.zeros((10, 30), bool)
    strip[2:4, :] = True  # 1 m wide
    block = np.zeros((10, 30), bool)
    block[2:6, 2:8] = True  # 2 m x 3 m
    assert not roofs.is_wide(strip, 3)
    assert roofs.is_wide(block, 3)


def test_merge_faces_joins_same_plane():
    rows, cols = np.mgrid[0:10, 0:20]
    rows, cols = rows.ravel(), cols.ravel()
    xyz = np.column_stack([cols * 0.5, -rows * 0.5, np.full(rows.size, 15.0)])
    left, right = np.nonzero(cols < 10)[0], np.nonzero(cols >= 10)[0]
    merged = roofs.merge_faces([left, right], xyz, rows, cols, (10, 20), 0.08)
    assert len(merged) == 1 and len(merged[0]) == 200


def test_merge_faces_keeps_step():
    rows, cols = np.mgrid[0:10, 0:20]
    rows, cols = rows.ravel(), cols.ravel()
    z = np.where(cols < 10, 15.0, 18.0)  # 3 m step between roof levels
    xyz = np.column_stack([cols * 0.5, -rows * 0.5, z])
    left, right = np.nonzero(cols < 10)[0], np.nonzero(cols >= 10)[0]
    assert len(roofs.merge_faces([left, right], xyz, rows, cols, (10, 20), 0.08)) == 2


def test_roofs_settings():
    assert load_settings().roofs.inset_m == 0.5
    with pytest.raises(ValueError):
        Roofs(ransac_dist_m=0)


def test_cli_roofs():
    p = cli.build_parser()
    a = p.parse_args(["roofs", "--limit", "2", "--restart"])
    assert a.limit == 2 and a.restart
