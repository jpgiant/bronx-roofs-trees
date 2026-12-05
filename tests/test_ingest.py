import geopandas as gpd
from shapely.geometry import Point

from rooftree.ingest import tidy_columns


def test_tidy_columns_lowercase_and_dedupe():
    gdf = gpd.GeoDataFrame(
        {"GEOID": ["a"], "geoid": ["b"], "Name": ["x"]}, geometry=[Point(0, 0)], crs=6538
    )
    out = tidy_columns(gdf)
    assert list(out.columns) == ["geoid", "name", "geom"]
    assert out["geoid"].iloc[0] == "a"
    assert out.geometry.name == "geom"
