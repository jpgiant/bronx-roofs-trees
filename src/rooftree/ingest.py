"""M1: download sources and load raw tables."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape
from sqlalchemy import text

from rooftree import db, lidar, sources
from rooftree.config import Settings
from rooftree.http import download, get_json, session

STEPS = [
    "boundary",
    "tiles",
    "buildings",
    "structures",
    "trees",
    "tracts",
    "hvi",
    "weather",
    "naip",
]
CENSUS_KEY_URL = "https://api.census.gov/data/key_signup.html"


def log_source(eng, source: str, url: str, rows: int | None, note: str = "") -> None:
    with eng.begin() as con:
        con.execute(
            text("INSERT INTO raw.source_log (source, url, rows, note) VALUES (:s, :u, :r, :n)"),
            {"s": source, "u": url, "r": rows, "n": note},
        )


def tidy_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Lower-case column names, keep the first of any duplicates, geometry column named geom."""
    geom = gdf.geometry.name
    gdf = gdf.rename(columns={c: c.lower() for c in gdf.columns if c != geom})
    gdf = gdf.loc[:, ~gdf.columns.duplicated()]
    return gdf.rename_geometry("geom")


def write(gdf: gpd.GeoDataFrame, table: str, eng, crs: int) -> int:
    """Replace raw.<table> with gdf in the working CRS."""
    gdf = tidy_columns(gdf.to_crs(crs))
    gdf.to_postgis(table, eng, schema="raw", if_exists="replace", index=False)
    return len(gdf)


def read_area(eng, crs: int, buffer_m: float) -> gpd.GeoDataFrame:
    """Bronx boundary buffered by buffer_m, in the working CRS."""
    b = gpd.read_postgis("SELECT geom FROM raw.boundary", eng, geom_col="geom")
    if b.empty:
        raise RuntimeError("raw.boundary is empty; run `rooftree ingest --only boundary`")
    return gpd.GeoDataFrame(geometry=b.to_crs(crs).buffer(buffer_m), crs=crs)


def bbox_ll(area: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    return tuple(round(v, 5) for v in area.to_crs(4326).total_bounds)


def clip(gdf: gpd.GeoDataFrame, area: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Rows of gdf intersecting the area."""
    poly = area.to_crs(gdf.crs).union_all()
    return gdf[gdf.intersects(poly)].copy()


# --- steps ---------------------------------------------------------------


def step_boundary(cfg: Settings, s, eng, area) -> str:
    url = cfg.sources.boroughs
    gdf = gpd.read_file(f"{url}?borocode={cfg.area.boro_code}")
    if gdf.empty:
        raise RuntimeError(f"no borough with borocode {cfg.area.boro_code}")
    n = write(gdf, "boundary", eng, cfg.area.crs)
    log_source(eng, "boundary", url, n)
    km2 = gdf.to_crs(cfg.area.crs).area.sum() / 1e6
    return f"boundary: {gdf['boroname'].iloc[0]}, {km2:.1f} km2 land"


def step_tiles(cfg: Settings, s, eng, area) -> str:
    url = cfg.sources.lidar_index
    index = gpd.read_file(url, bbox=area)  # bbox reprojected to the index CRS by geopandas
    index = lidar.tile_urls(index, url.rsplit("/", 1)[0]).to_crs(cfg.area.crs)
    tiles = lidar.select_tiles(index, area)
    tiles["area_m2"] = tiles.area
    cols = ["filename", "url", "area_m2", tiles.geometry.name]
    n = write(tiles[cols], "lidar_index", eng, cfg.area.crs)
    log_source(eng, "lidar_index", url, n, cfg.lidar.survey)
    km2 = tiles["area_m2"].sum() / 1e6
    return f"tiles: {n} of {len(index)} in the bbox touch the Bronx, {km2:.0f} km2 of tiles"


def step_buildings(cfg: Settings, s, eng, area) -> str:
    url = cfg.sources.buildings
    gdf = clip(sources.arcgis_features(s, url, bbox_ll(area)), area)
    n = write(gdf, "buildings", eng, cfg.area.crs)
    log_source(eng, "buildings", url, n)
    return f"buildings: {n:,}"


def step_structures(cfg: Settings, s, eng, area) -> str:
    url = cfg.sources.structures
    # bridges, rail bridges, footbridges, viaducts, overpasses; tunnels (2310) left out
    where = "FEATURE_CODE <> 2310"
    gdf = clip(sources.arcgis_features(s, url, bbox_ll(area), where=where), area)
    n = write(gdf, "structures", eng, cfg.area.crs)
    log_source(eng, "structures", url, n, "NYC Planimetrics 2022, Transport Structure")
    return f"structures: {n:,}"


def step_trees(cfg: Settings, s, eng, area) -> str:
    url = cfg.sources.trees
    rows = sources.socrata_rows(s, url, {"$where": sources.within_box("location", bbox_ll(area))})
    gdf = clip(sources.points_from_socrata(rows), area)
    n = write(gdf, "trees", eng, cfg.area.crs)
    log_source(eng, "trees", url, n)
    return f"trees: {n:,} points"


def step_tracts(cfg: Settings, s, eng, area) -> str:
    src = cfg.sources
    st, co = cfg.area.county_fips[:2], cfg.area.county_fips[2:]
    tracts = sources.arcgis_features(
        s, src.tracts, bbox_ll(area), where=f"STATE='{st}' AND COUNTY='{co}'"
    )
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        raise RuntimeError(f"CENSUS_API_KEY missing in .env (free key: {CENSUS_KEY_URL})")
    acs_url = f"{src.acs_api}/{src.acs_year}/acs/acs5"
    params = {
        "get": ",".join(src.acs_vars),
        "for": "tract:*",
        "in": f"state:{st} county:{co}",
        "key": key,
    }
    rows = get_json(s, acs_url, params)
    acs = sources.census_table(rows, src.acs_vars)
    tracts = tracts.rename(columns={"GEOID": "geoid"})
    gdf = tracts.merge(acs, on="geoid", how="left")
    n = write(gdf, "tracts", eng, cfg.area.crs)
    log_source(eng, "tracts", src.tracts, n)
    log_source(eng, "acs", acs_url, len(acs), ",".join(src.acs_vars))
    missing = int(gdf[src.acs_vars[0]].isna().sum())
    return f"tracts: {n}, ACS {src.acs_year} joined, {missing} without {src.acs_vars[0]}"


def step_hvi(cfg: Settings, s, eng, area) -> str:
    src = cfg.sources
    hvi = pd.DataFrame(sources.socrata_rows(s, src.hvi))
    zcta = sources.arcgis_features(s, src.zcta, bbox_ll(area))
    zcta["zcta20"] = zcta["GEOID"].astype(str)
    hvi["zcta20"] = hvi["zcta20"].astype(str).str.zfill(5)
    gdf = clip(zcta.merge(hvi, on="zcta20", how="inner"), area)
    gdf["hvi"] = pd.to_numeric(gdf["hvi"], errors="coerce")
    n = write(gdf[["zcta20", "hvi", "geometry"]], "hvi", eng, cfg.area.crs)
    log_source(eng, "hvi", src.hvi, n, "HVI by ZCTA 2020")
    return f"hvi: {n} ZIP areas"


def step_weather(cfg: Settings, s, eng, area) -> str:
    from pvlib.iotools import get_pvgis_tmy

    c = area.to_crs(4326).union_all().centroid
    res = get_pvgis_tmy(c.y, c.x, map_variables=True)
    # return shape differs across pvlib versions: data first, metadata last
    data, meta = res[0], res[-1]
    out = cfg.paths.raw / "tmy_pvgis.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out)
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=2, default=str))
    log_source(eng, "tmy", "PVGIS TMY", len(data), f"lat {c.y:.4f} lon {c.x:.4f}")
    return f"weather: {len(data)} hourly rows -> {out.name}"


def step_naip(cfg: Settings, s, eng, area) -> str:
    from pystac_client import Client

    geom = area.to_crs(4326).union_all().__geo_interface__
    items = Client.open(cfg.sources.stac_api).search(collections=["naip"], intersects=geom)
    rows, geoms = [], []
    for it in items.items():
        rows.append(
            {
                "id": it.id,
                "year": int(it.properties.get("naip:year") or it.datetime.year),
                "datetime": it.datetime,
                "gsd": it.properties.get("gsd"),
                "href": it.assets["image"].href,
            }
        )
        geoms.append(shape(it.geometry))
    if not rows:
        return "naip: no items"
    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=4326)
    n = write(gdf, "naip_items", eng, cfg.area.crs)
    log_source(eng, "naip", cfg.sources.stac_api, n)
    years = gdf.groupby("year").size()
    return "naip: " + ", ".join(f"{y} ({k} tiles)" for y, k in years.items())


STEP_FUNCS = {
    "boundary": step_boundary,
    "tiles": step_tiles,
    "buildings": step_buildings,
    "structures": step_structures,
    "trees": step_trees,
    "tracts": step_tracts,
    "hvi": step_hvi,
    "weather": step_weather,
    "naip": step_naip,
}


def run(cfg: Settings, only: list[str] | None = None) -> list[str]:
    eng = db.engine(cfg.db)
    s = session(cfg.sources.user_agent)
    out = []
    for name in only or STEPS:
        t0 = time.time()
        print(f"{name} ...", end="\r", flush=True)
        area = None if name == "boundary" else read_area(eng, cfg.area.crs, cfg.area.buffer_m)
        msg = STEP_FUNCS[name](cfg, s, eng, area)
        line = f"{msg}  [{time.time() - t0:.0f} s]"
        print(line)
        out.append(line)
    return out


# --- LiDAR download ------------------------------------------------------


def done_files(eng) -> set[str]:
    with eng.connect() as con:
        return {r[0] for r in con.execute(text("SELECT filename FROM raw.lidar_files"))}


def record_file(eng, row: dict) -> None:
    with eng.begin() as con:
        con.execute(
            text(
                "INSERT INTO raw.lidar_files "
                "(filename, url, laz_mb, points, density, classes) "
                "VALUES (:filename, :url, :laz_mb, :points, :density, "
                "CAST(:classes AS jsonb)) "
                "ON CONFLICT (filename) DO UPDATE SET laz_mb = EXCLUDED.laz_mb, "
                "points = EXCLUDED.points, density = EXCLUDED.density, "
                "classes = EXCLUDED.classes, done_at = now()"
            ),
            {**row, "classes": json.dumps(row["classes"])},
        )


def fetch(ua: str, url: str, dest: Path) -> Path:
    """Download in a worker thread; one session per call."""
    return download(session(ua), url, dest)


def download_lidar(cfg: Settings, limit: int | None = None, workers: int | None = None) -> dict:
    """Download COPC tiles in parallel, then record stats per tile; skips finished tiles."""
    eng = db.engine(cfg.db)
    tiles = pd.read_sql("SELECT filename, url, area_m2 FROM raw.lidar_index ORDER BY filename", eng)
    # rows for files from an earlier index are ignored
    done = done_files(eng) & set(tiles["filename"])
    todo = tiles[~tiles["filename"].isin(done)]
    if limit:
        todo = todo.head(limit)
    lazdir: Path = cfg.paths.laz
    if lidar.free_gb(lazdir) < cfg.lidar.min_free_gb:
        print(f"not started: less than {cfg.lidar.min_free_gb:g} GB free")
        return {"done_now": 0, "done_total": len(done), "tiles": len(tiles)}

    workers = workers or cfg.lidar.workers
    ok, failed, mb, t0 = 0, [], 0.0, time.time()
    print(f"{len(todo)} tiles to fetch, {workers} at a time")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(fetch, cfg.sources.user_agent, t.url, lazdir / t.filename): t
            for t in todo.itertuples()
        }
        # stats and database writes stay in the main thread
        for fut in as_completed(jobs):
            t = jobs[fut]
            try:
                laz = fut.result()
                stats = lidar.tile_stats(laz, t.area_m2)
            except Exception as e:  # keep going; failed tiles are retried on the next run
                failed.append(t.filename)
                print(f"failed {t.filename}: {e}")
                continue
            laz_mb = laz.stat().st_size / 1e6
            record_file(eng, {"filename": t.filename, "url": t.url, "laz_mb": laz_mb, **stats})
            ok += 1
            mb += laz_mb
            rate = mb / max(time.time() - t0, 1)
            print(
                f"[{ok}/{len(todo)}] {t.filename}: {stats['points']:,} pts, "
                f"{stats['density']} pts/m2, {laz_mb:.0f} MB  ({rate:.1f} MB/s overall)"
            )
            if lidar.free_gb(lazdir) < cfg.lidar.min_free_gb:
                print(f"stopping: less than {cfg.lidar.min_free_gb:g} GB free")
                for f in jobs:
                    f.cancel()
                break
    return {
        "done_now": ok,
        "done_total": len(done) + ok,
        "tiles": len(tiles),
        "failed": failed,
        "minutes": round((time.time() - t0) / 60, 1),
    }
