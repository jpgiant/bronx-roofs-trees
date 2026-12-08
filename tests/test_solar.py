import math

import numpy as np
import pytest
from affine import Affine
from shapely.geometry import box

from rooftree import cli, solar
from rooftree.config import Solar, load_settings

TR = Affine(1, 0, 0, 0, -1, 200)  # 200 x 200 grid of 1 m cells


def one_point(z):
    return (
        np.array([100.5], "float32"),
        np.array([100.5], "float32"),
        np.array([z], "float32"),
    )


def test_ray_steps():
    d = solar.ray_steps(150, 1.0)
    assert d[0] == 1 and d[-1] == 150
    assert np.all(np.diff(d) > 0)


def test_pool_max():
    a = np.arange(25, dtype="float32").reshape(5, 5)
    a[0, 0] = np.nan
    p = solar.pool_max(a, 2)
    assert p.shape == (3, 3)
    assert p[0, 0] == 6 and p[2, 2] == 24


def test_plane_rise():
    theta = np.array([0.0, 90.0, 180.0])
    r = solar.plane_rise(np.array([45.0, 3.0]), np.array([180.0, np.nan]), theta)
    assert r[0] == pytest.approx([1.0, 0.0, -1.0], abs=1e-9)
    assert r[1].tolist() == [0.0, 0.0, 0.0]


def test_horizon_wall_to_south():
    surf = np.zeros((200, 200), "float32")
    surf[110:130, :] = 10.3  # wall 10 m above the point, starting 11 m south
    xs, ys, z = one_point(0.3)
    rise = np.zeros((1, 36), "float32")
    h = solar.horizons(surf, TR, xs, ys, z, rise, solar.ray_steps(50, 1.0), 36)
    assert h[0, 18] == pytest.approx(math.degrees(math.atan(10 / 11)), abs=0.01)
    assert h[0, 0] == 0.0


def test_own_plane_is_not_an_obstacle():
    # roof plane rising 0.5 m per metre to the north (aspect 180)
    yc = 200 - np.arange(200) - 0.5
    surf = np.repeat((0.5 * yc)[:, None], 200, axis=1).astype("float32")
    xs, ys, z = one_point(0.5 * 100.5 + 0.3)
    steps = solar.ray_steps(30, 1.0)
    theta = np.arange(36) * 10.0
    rise = solar.plane_rise(np.array([math.degrees(math.atan(0.5))]), np.array([180.0]), theta)
    h = solar.horizons(surf, TR, xs, ys, z, rise.astype("float32"), steps, 36)
    assert h.max() == pytest.approx(0.0, abs=1e-6)
    # without the plane test the roof itself would block the north
    h0 = solar.horizons(surf, TR, xs, ys, z, np.zeros((1, 36), "float32"), steps, 36)
    assert h0[0, 0] > 20


def test_sky_visible():
    hp = np.zeros((2, 36))
    h = np.vstack([np.zeros(36), np.full(36, 30.0)])
    v = solar.sky_visible(h, hp)
    assert v[0] == pytest.approx(1.0) and v[1] == pytest.approx(0.75)


def sun_hours(block):
    return {
        "elevation": np.array([30.0, 60.0], "float32"),
        "zenith": np.array([60.0, 30.0]),
        "azimuth": np.array([150.0, 180.0]),
        "dni": np.array([500.0, 800.0]),
        "dhi": np.array([100.0, 120.0]),
        "ghi": np.array([350.0, 813.0]),
        "tree_block": np.full(2, block),
    }


def test_face_light_flat():
    sun = sun_hours(1.0)
    beam, sky, ground = solar.face_light(2.0, None, sun, 0.2)
    assert beam == pytest.approx(sun["dni"] * np.cos(np.radians(sun["zenith"])))
    assert sky == pytest.approx(sun["dhi"]) and ground == 0.0


@pytest.mark.parametrize("block", [1.0, 0.5])
def test_point_energy_trees(block):
    sun = sun_hours(block)
    beam, sky, ground = solar.face_light(0.0, None, sun, 0.2)
    zero = np.zeros((1, 36))
    full = np.full((1, 36), 90.0)  # crown over every direction
    open_ = solar.point_energy(zero, zero, zero, beam, sky, ground, sun, 36)
    assert open_["with"][0] == pytest.approx(open_["open"])
    e = solar.point_energy(full, zero, zero, beam, sky, ground, sun, 36)
    assert e["bld"][0] == pytest.approx(open_["open"])
    assert e["with"][0] == pytest.approx((1 - block) * open_["open"], abs=1e-6)


def test_usable_rules():
    p = Solar().model_dump()
    assert solar.usable(30, 180.0, 20, p)
    assert solar.usable(30, 90.0, 20, p)
    assert not solar.usable(30, 0.0, 20, p)  # north
    assert not solar.usable(50, 180.0, 20, p)  # too steep
    assert not solar.usable(2, None, 5, p)  # too small
    assert solar.usable_area(2, None, 100, 100, p) == pytest.approx(70)
    assert solar.usable_area(30, 180.0, 100, 115.5, p) == pytest.approx(115.5 * 0.85)


def test_sample_points():
    assert len(solar.sample_points(box(0, 0, 10, 10), 2.0)) == 25
    assert len(solar.sample_points(box(0.1, 0.1, 0.5, 0.5), 2.0)) == 1


def test_solar_settings():
    assert load_settings().solar.directions == 36
    with pytest.raises(ValueError):
        Solar(efficiency=1.5)


def test_cli_solar():
    a = cli.build_parser().parse_args(["solar", "--limit", "3", "--workers", "2"])
    assert a.limit == 3 and a.workers == 2 and not a.restart
