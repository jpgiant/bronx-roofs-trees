import geopandas as gpd
from shapely.geometry import box

from rooftree import lidar


def test_select_tiles_intersecting_only():
    index = gpd.GeoDataFrame(
        {"filename": ["b.laz", "a.laz", "far.laz"]},
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10), box(100, 100, 110, 110)],
        crs=6538,
    )
    area = gpd.GeoDataFrame(geometry=[box(5, 5, 15, 8)], crs=6538)
    out = lidar.select_tiles(index, area)
    assert list(out["filename"]) == ["a.laz", "b.laz"]


def test_tile_urls_from_url_column():
    idx = gpd.GeoDataFrame(
        {"URL": ["https://x/9306/20170503_1.copc.laz"], "Name": ["ignored"]},
        geometry=[box(0, 0, 1, 1)],
        crs=6347,
    )
    out = lidar.tile_urls(idx, "https://base")
    assert out["url"].iloc[0] == "https://x/9306/20170503_1.copc.laz"
    assert out["filename"].iloc[0] == "20170503_1.copc.laz"


def test_tile_urls_from_name_column():
    idx = gpd.GeoDataFrame({"Name": ["20170504_2.copc.laz"]}, geometry=[box(0, 0, 1, 1)], crs=6347)
    out = lidar.tile_urls(idx, "https://base/9306/")
    assert out["url"].iloc[0] == "https://base/9306/20170504_2.copc.laz"


def test_stats_pipeline_has_no_writer():
    stages = lidar.stats_pipeline("t.copc.laz")
    assert [s["type"] for s in stages] == ["readers.las", "filters.stats"]


def test_class_counts():
    meta = {
        "statistic": [
            {"name": "Classification", "counts": ["1.000000/120", "2.000000/80", "7.000000/3"]}
        ]
    }
    assert lidar.class_counts(meta) == {1: 120, 2: 80, 7: 3}
    assert lidar.class_counts({}) == {}


def test_free_gb(tmp_path):
    assert lidar.free_gb(tmp_path / "new") > 0
