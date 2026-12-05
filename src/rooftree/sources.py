"""Readers for ArcGIS REST layers, Socrata (NYC Open Data) and the Census API."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape

from rooftree.http import get_json

ARCGIS_PAGE = 1000
SOCRATA_PAGE = 20000  # larger pages time out on filtered queries
CENSUS_MISSING = -666666666  # ACS code for "not available"


def progress(url: str, n: int) -> None:
    """Running count on one console line."""
    name = url.rstrip("/").split("/")[-1] if "/resource/" in url else url.split("/services/")[-1]
    print(f"  {name}: {n:,} rows", end="\r", flush=True)


def progress_end() -> None:
    print(" " * 100, end="\r", flush=True)


def arcgis_features(
    s: requests.Session,
    layer_url: str,
    bbox: tuple[float, float, float, float],
    where: str = "1=1",
    out_fields: str = "*",
    page: int = ARCGIS_PAGE,
) -> gpd.GeoDataFrame:
    """All features of an ArcGIS layer intersecting a lon/lat bbox, paged by resultOffset."""
    params = {
        "where": where,
        "geometry": ",".join(str(v) for v in bbox),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": out_fields,
        "outSR": 4326,
        "returnGeometry": "true",
        "resultRecordCount": page,
        "f": "geojson",
    }
    feats, offset = [], 0
    while True:
        data = get_json(s, f"{layer_url}/query", {**params, "resultOffset": offset})
        if "error" in data:
            raise RuntimeError(f"{layer_url}: {data['error']}")
        batch = data.get("features", [])
        feats.extend(batch)
        progress(layer_url, len(feats))
        more = data.get("properties", {}).get("exceededTransferLimit") or len(batch) == page
        if not batch or not more:
            break
        offset += len(batch)
    progress_end()
    if not feats:
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    return gpd.GeoDataFrame.from_features(feats, crs=4326)


def socrata_rows(
    s: requests.Session, url: str, params: dict | None = None, page: int = SOCRATA_PAGE
) -> list[dict]:
    """All rows of a Socrata JSON endpoint, paged by $offset."""
    rows, offset = [], 0
    while True:
        q = {"$limit": page, "$offset": offset, "$order": ":id", **(params or {})}
        batch = get_json(s, url, q)
        rows.extend(batch)
        progress(url, len(rows))
        if len(batch) < page:
            progress_end()
            return rows
        offset += page


def points_from_socrata(rows: list[dict], field: str = "location") -> gpd.GeoDataFrame:
    """GeoDataFrame from Socrata rows holding a GeoJSON point column."""
    df = pd.DataFrame(rows)
    if df.empty:
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    geom = df.pop(field).map(lambda g: shape(g) if isinstance(g, dict) else None)
    # drop Socrata computed region columns and any text geometry column
    df = df.drop(columns=[c for c in df.columns if c.startswith(":@") or c == "geometry"])
    return gpd.GeoDataFrame(df, geometry=geom, crs=4326)


def within_box(field: str, bbox: tuple[float, float, float, float]) -> str:
    """SoQL within_box clause; bbox is (west, south, east, north)."""
    w, so, e, n = bbox
    return f"within_box({field}, {n}, {w}, {so}, {e})"


def census_table(rows: list[list[str]], variables: list[str]) -> pd.DataFrame:
    """Census API rows (header first) to a frame with numeric variables and a tract GEOID."""
    df = pd.DataFrame(rows[1:], columns=rows[0])
    for v in variables:
        df[v] = pd.to_numeric(df[v], errors="coerce")
        df.loc[df[v] <= CENSUS_MISSING, v] = pd.NA
    df["geoid"] = df["state"] + df["county"] + df["tract"]
    return df[["geoid", *variables]]
