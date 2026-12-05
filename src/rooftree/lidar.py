"""LiDAR tile selection and per-tile statistics."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import geopandas as gpd
import pandas as pd


def select_tiles(index: gpd.GeoDataFrame, area: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Tiles from the index that intersect the area; both in the same CRS."""
    poly = area.union_all()
    keep = index[index.intersects(poly)].copy()
    return keep.sort_values("filename").reset_index(drop=True)


def tile_urls(index: gpd.GeoDataFrame, base_url: str) -> gpd.GeoDataFrame:
    """Add filename and url columns; uses a URL column when the index has one."""
    out = index.copy()
    url_col = next(
        (
            c
            for c in out.columns
            if c != out.geometry.name
            # pandas 3 stores text as a string dtype, older versions as object
            and (pd.api.types.is_string_dtype(out[c]) or out[c].dtype == object)
            and out[c].astype(str).str.startswith("http").all()
        ),
        None,
    )
    if url_col:
        out["url"] = out[url_col]
    else:
        # fall back to a name column joined to the folder URL
        name_col = next(c for c in out.columns if c.lower() in ("name", "filename", "location"))
        out["url"] = base_url.rstrip("/") + "/" + out[name_col].astype(str)
    out["filename"] = out["url"].str.rsplit("/", n=1).str[-1]
    return out


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def stats_pipeline(path: Path) -> list[dict]:
    """PDAL stages: read a (COPC) LAZ file and count points per class."""
    return [
        {"type": "readers.las", "filename": str(path)},
        {"type": "filters.stats", "dimensions": "Classification", "count": "Classification"},
    ]


def class_counts(stats_meta: dict) -> dict[int, int]:
    """Point counts per class from filters.stats metadata ("value/count" strings)."""
    out: dict[int, int] = {}
    for stat in stats_meta.get("statistic", []):
        if stat.get("name") != "Classification":
            continue
        for item in stat.get("counts", []):
            value, _, n = item.partition("/")
            out[int(float(value))] = int(n)
    return out


def tile_stats(path: Path, area_m2: float) -> dict:
    """Point count, class counts and density for one tile."""
    import pdal

    p = pdal.Pipeline(json.dumps(stats_pipeline(path)))
    points = p.execute_streaming(chunk_size=1_000_000)
    stats = p.metadata["metadata"].get("filters.stats", {})
    if isinstance(stats, list):
        stats = stats[0]
    density = points / area_m2 if area_m2 and not pd.isna(area_m2) else None
    return {
        "points": int(points),
        "classes": class_counts(stats),
        "density": round(density, 2) if density else None,
    }
