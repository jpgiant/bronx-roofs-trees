import pytest

from rooftree import sources


class FakeResponse:
    def __init__(self, data, status=200, url="http://x"):
        self._data, self.status_code, self.url = data, status, url

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    """Returns queued payloads and records request params."""

    def __init__(self, payloads):
        self.payloads, self.calls = list(payloads), []

    def get(self, url, params=None, timeout=None, stream=False):
        self.calls.append(params or {})
        return FakeResponse(self.payloads.pop(0))


def feature(i):
    return {
        "type": "Feature",
        "properties": {"id": i},
        "geometry": {"type": "Point", "coordinates": [-73.9, 40.85]},
    }


def test_arcgis_pages_until_short_batch():
    s = FakeSession(
        [
            {"type": "FeatureCollection", "features": [feature(1), feature(2)]},
            {"type": "FeatureCollection", "features": [feature(3)]},
        ]
    )
    gdf = sources.arcgis_features(s, "http://layer", (-74, 40.7, -73.7, 41), page=2)
    assert list(gdf["id"]) == [1, 2, 3]
    assert [c["resultOffset"] for c in s.calls] == [0, 2]
    assert gdf.crs.to_epsg() == 4326


def test_arcgis_error_raises():
    s = FakeSession([{"error": {"code": 400, "message": "bad"}}])
    with pytest.raises(RuntimeError):
        sources.arcgis_features(s, "http://layer", (0, 0, 1, 1))


def test_socrata_pages():
    s = FakeSession([[{"a": 1}, {"a": 2}], [{"a": 3}]])
    rows = sources.socrata_rows(s, "http://soda", {"$where": "x"}, page=2)
    assert [r["a"] for r in rows] == [1, 2, 3]
    assert [c["$offset"] for c in s.calls] == [0, 2]
    assert s.calls[0]["$where"] == "x"


def test_within_box_order():
    # SoQL wants north-west corner first, then south-east
    assert sources.within_box("loc", (-74.0, 40.7, -73.7, 40.9)) == (
        "within_box(loc, 40.9, -74.0, 40.7, -73.7)"
    )


def test_points_from_socrata_drops_extra_columns():
    rows = [
        {
            "objectid": "1",
            "geometry": "POINT (1 2)",
            ":@computed_region_x": "5",
            "location": {"type": "Point", "coordinates": [-73.9, 40.85]},
        },
        {"objectid": "2", "location": None},
    ]
    gdf = sources.points_from_socrata(rows)
    assert list(gdf.columns) == ["objectid", "geometry"]
    assert gdf.geometry.iloc[0].x == -73.9
    assert gdf.geometry.iloc[1] is None


def test_census_table_missing_codes():
    rows = [
        ["B19013_001E", "state", "county", "tract"],
        ["52000", "36", "005", "000100"],
        ["-666666666", "36", "005", "000200"],
    ]
    df = sources.census_table(rows, ["B19013_001E"])
    assert list(df["geoid"]) == ["36005000100", "36005000200"]
    assert df["B19013_001E"].iloc[0] == 52000
    assert df["B19013_001E"].isna().iloc[1]
