"""Static files for the web map.

roofs.pmtiles   buildings (mid zooms), roof faces (solar, tree loss, conflict level),
                buildings not assessed
trees.pmtiles   crowns (height, role) + main shade links
canopy.pmtiles  canopy height as PNG tiles (from the CHM)
tracts.geojson  tract classes and figures
bronx.geojson   borough outline
summary.json    headline numbers
showcase.copc.laz  LiDAR points for one small area (3D viewer)
shade/          one PNG PMTiles per sun position + shade.json index
"""

from __future__ import annotations

import json
import math
import time
from datetime import date
from pathlib import Path

from rooftree.config import Settings
from rooftree.grid import bounds_str, grid_dir, log_run

STEPS = ["roofs", "trees", "canopy", "tracts", "summary", "showcase", "shade"]

# web mercator pixel size at zoom 0 for 256 px tiles
Z0_RES = 2 * math.pi * 6378137 / 256

# face classes: 0 usable, 1 north-facing, 2 small, 3 steep
FACES = """
SELECT f.bid * 100 + f.face_id AS i,
       CASE WHEN s.usable THEN 0
            WHEN f.slope_deg > :max_slope THEN 3
            WHEN f.area_m2 < :min_area THEN 2
            ELSE 1 END AS cls,
       round(s.kwh_m2)::int AS kwh_m2,
       CASE WHEN s.usable THEN round(s.kwh_year)::int END AS kwh_y,
       round(s.tree_loss_pct::numeric, 1)::float8 AS loss,
       CASE cf.level WHEN 'severe' THEN 2 WHEN 'conflict' THEN 1 ELSE 0 END AS lvl,
       round(bs.kwh_year)::int AS b_kwh_y,
       round(f.area_m2)::int AS area,
       ST_Transform(ST_SimplifyPreserveTopology(f.geom, :tol), 4326) AS geom
FROM geom.roof_faces f
LEFT JOIN results.roof_solar s USING (bid, face_id)
LEFT JOIN results.conflict_faces cf USING (bid, face_id)
LEFT JOIN results.building_solar bs ON bs.bid = f.bid
"""

# whole buildings for mid zooms: yearly kWh, kWh per m2 of footprint, worst conflict level
BUILDINGS = """
WITH b AS (SELECT bid, ST_Transform(geom, 6538) AS g FROM raw.buildings),
cf AS (
    SELECT bid, max(CASE level WHEN 'severe' THEN 2 ELSE 1 END) AS lvl
    FROM results.conflict_faces GROUP BY bid
)
SELECT b.bid AS i,
       round(bs.kwh_year)::int AS kwh_y,
       CASE WHEN ST_Area(b.g) > 0 THEN round(bs.kwh_year / ST_Area(b.g))::int END AS kwh_fp,
       round(bs.tree_loss_pct::numeric, 1)::float8 AS loss,
       coalesce(cf.lvl, 0) AS lvl,
       ST_Transform(ST_SimplifyPreserveTopology(b.g, :tol), 4326) AS geom
FROM b
JOIN results.building_solar bs ON bs.bid = b.bid
LEFT JOIN cf ON cf.bid = b.bid
WHERE bs.status <> 'not_assessed'
"""

# footprints built after the LiDAR survey (no roof faces)
NEW_BUILDINGS = """
SELECT b.bid AS i,
       ST_Transform(ST_SimplifyPreserveTopology(ST_Transform(b.geom, 6538), :tol), 4326) AS geom
FROM raw.buildings b
JOIN results.roof_buildings r USING (bid)
WHERE r.status = 'after_survey'
"""

# roles: 0 other, 1 street tree, 2 removed, 3 shades a good roof
CROWNS = """
SELECT row_number() OVER (ORDER BY c.tree_id)::int AS i,
       round(c.height_m)::int AS h,
       CASE r.role WHEN 'shades_solar' THEN 3 WHEN 'removed' THEN 2
                   WHEN 'street_tree' THEN 1 ELSE 0 END AS role,
       coalesce(r.main_shader, false)::int AS main,
       coalesce(r.removed, false)::int AS rem,
       ST_Transform(ST_SimplifyPreserveTopology(c.geom, :tol), 4326) AS geom
FROM geom.crowns c
LEFT JOIN results.crown_role r USING (tree_id)
"""

LINKS = """
SELECT row_number() OVER (ORDER BY l.bid, l.face_id, l.tree_id)::int AS i,
       l.bid * 100 + l.face_id AS face,
       round(l.share::numeric, 2)::float8 AS share,
       round(l.kwh_lost)::int AS kwh,
       ST_Transform(ST_MakeLine(ST_ClosestPoint(f.geom, t.geom), t.geom), 4326) AS geom
FROM results.shade_links l
JOIN geom.roof_faces f USING (bid, face_id)
JOIN geom.treetops t USING (tree_id)
WHERE l.main
"""

TRACTS = """
SELECT c.geoid, c.tract_class AS cls, c.population::int AS pop,
       round(s.canopy_pct::numeric, 1)::float8 AS canopy,
       round(s.hvi::numeric, 1)::float8 AS hvi,
       round(s.income)::int AS income,
       s.priority_order AS need_rank,
       round(c.solar_mwh_km2)::int AS solar,
       c.conflict_faces AS conflicts,
       round(c.kwh_lost / 1000)::int AS mwh_lost,
       c.removed_trees AS removed,
       round(c.removed_per_canopy_km2)::int AS removed_km2,
       ST_Transform(ST_SimplifyPreserveTopology(ST_Transform(c.geom, 6538), :tol), 4326) AS geom
FROM results.tract_conflict c
JOIN results.tract_stats s USING (geoid)
"""

BOUNDARY = """
SELECT ST_Transform(ST_SimplifyPreserveTopology(ST_Union(ST_Transform(geom, 6538)), :tol), 4326)
       AS geom
FROM raw.boundary
"""

# --- helpers -------------------------------------------------------------


def zoom_res(z: int) -> float:
    """Web mercator metres per pixel (256 px tiles) at zoom z."""
    return Z0_RES / 2**z


def overview_levels(minzoom: int, maxzoom: int) -> list[int]:
    """Overview factors that add zooms maxzoom-1 down to minzoom."""
    return [2**k for k in range(1, maxzoom - minzoom + 1)]


def color_table(breaks: list[float], colors: list[str], alpha: list[int] | None = None) -> str:
    """gdaldem color-relief table with hard steps; below breaks[0] and nodata transparent.

    colors[i] fills breaks[i] up to breaks[i + 1]; the last colour has no upper limit.
    alpha: opacity per colour (0-255), default opaque.
    """
    if len(breaks) != len(colors):
        raise ValueError("one colour per break")
    alpha = alpha or [255] * len(colors)
    if len(alpha) != len(colors):
        raise ValueError("one alpha per colour")
    rgb = [tuple(int(c.lstrip("#")[k : k + 2], 16) for k in (0, 2, 4)) for c in colors]
    lines = ["nv 0 0 0 0", "0 0 0 0 0", f"{breaks[0] - 0.01:g} 0 0 0 0"]
    for i, (b, (r, g, bl), a) in enumerate(zip(breaks, rgb, alpha, strict=True)):
        top = breaks[i + 1] - 0.01 if i + 1 < len(breaks) else 1000
        lines += [f"{b:g} {r} {g} {bl} {a}", f"{top:g} {r} {g} {bl} {a}"]
    return "\n".join(lines) + "\n"


def square(x: float, y: float, size: float) -> tuple[float, float, float, float]:
    h = size / 2
    return (x - h, y - h, x + h, y + h)


def out_dir(cfg: Settings) -> Path:
    p = cfg.paths.data / "web"
    p.mkdir(parents=True, exist_ok=True)
    return p


def read(eng, sql: str, params: dict):
    import geopandas as gpd
    from sqlalchemy import text

    with eng.connect() as con:
        return gpd.read_postgis(text(sql), con, geom_col="geom", params=params)


def write_pmtiles(dst: Path, layers: dict, minzoom: int, maxzoom: int, name: str) -> None:
    """Vector PMTiles with one MVT layer per GeoDataFrame.

    layers: name -> (gdf, minzoom, maxzoom); per-layer zooms go in the CONF option.
    """
    from osgeo import gdal

    gdal.UseExceptions()
    tmp = dst.with_suffix(".gpkg")
    tmp.unlink(missing_ok=True)
    conf = {}
    for lname, (gdf, lmin, lmax) in layers.items():
        gdf.to_file(tmp, layer=lname, driver="GPKG", engine="pyogrio")
        conf[lname] = {"minzoom": lmin, "maxzoom": lmax}
    dst.unlink(missing_ok=True)
    gdal.VectorTranslate(
        str(dst),
        str(tmp),
        format="PMTiles",
        datasetCreationOptions=[
            f"MINZOOM={minzoom}",
            f"MAXZOOM={maxzoom}",
            f"NAME={name}",
            f"CONF={json.dumps(conf)}",
        ],
    )
    tmp.unlink(missing_ok=True)


def write_geojson(dst: Path, gdf) -> None:
    dst.unlink(missing_ok=True)
    gdf = gdf.copy()
    gdf["geom"] = gdf.geometry.set_precision(1e-6)
    gdf.to_file(
        dst, driver="GeoJSON", engine="pyogrio", layer_options={"COORDINATE_PRECISION": "6"}
    )


# --- steps ---------------------------------------------------------------


def step_roofs(cfg: Settings, eng, out: Path) -> dict:
    w, s = cfg.web, cfg.solar
    faces = read(
        eng,
        FACES,
        {"tol": w.simplify_m, "max_slope": s.max_slope_deg, "min_area": s.min_area_m2},
    )
    new = read(eng, NEW_BUILDINGS, {"tol": w.simplify_m})
    bld = read(eng, BUILDINGS, {"tol": w.building_simplify_m})
    lo, hi, bmin = w.vector_minzoom, w.vector_maxzoom, w.building_minzoom
    dst = out / "roofs.pmtiles"
    # buildings below the face zooms; footprints built after 2017 at every zoom
    write_pmtiles(
        dst,
        {
            "buildings": (bld, bmin, lo - 1),
            "faces": (faces, lo, hi),
            "new": (new, bmin, hi),
        },
        bmin,
        hi,
        "Bronx roof faces",
    )
    return {
        "buildings": len(bld),
        "faces": len(faces),
        "new_buildings": len(new),
        "mb": round(dst.stat().st_size / 1e6, 1),
    }


def step_trees(cfg: Settings, eng, out: Path) -> dict:
    w = cfg.web
    crowns = read(eng, CROWNS, {"tol": w.simplify_m})
    links = read(eng, LINKS, {})
    dst = out / "trees.pmtiles"
    write_pmtiles(
        dst,
        {
            "crowns": (crowns, w.vector_minzoom, w.vector_maxzoom),
            "links": (links, w.vector_minzoom, w.vector_maxzoom),
        },
        w.vector_minzoom,
        w.vector_maxzoom,
        "Bronx tree crowns",
    )
    return {"crowns": len(crowns), "links": len(links), "mb": round(dst.stat().st_size / 1e6, 1)}


def raster_pmtiles(
    src: Path,
    dst: Path,
    table_text: str,
    resample: str,
    minzoom: int,
    maxzoom: int,
    name: str,
    work: Path,
    keep: bool,
) -> None:
    """Single-band raster -> web mercator at maxzoom -> colour table -> PNG PMTiles."""
    from osgeo import gdal

    gdal.UseExceptions()
    try:
        from pmtiles.convert import mbtiles_to_pmtiles
    except ImportError as e:
        raise RuntimeError("raster tiles need the pmtiles package: pip install pmtiles") from e

    work.mkdir(parents=True, exist_ok=True)
    stem = dst.stem
    merc, rgba = work / f"{stem}_3857.tif", work / f"{stem}_rgba.tif"
    table, mbt = work / f"{stem}_colors.txt", work / f"{stem}.mbtiles"
    for p in (merc, rgba, mbt, dst):
        p.unlink(missing_ok=True)

    res = zoom_res(maxzoom)
    gdal.Warp(
        str(merc),
        str(src),
        dstSRS="EPSG:3857",
        xRes=res,
        yRes=res,
        targetAlignedPixels=True,
        resampleAlg=resample,
        creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"],
    )
    table.write_text(table_text, encoding="ascii")
    gdal.DEMProcessing(
        str(rgba),
        str(merc),
        "color-relief",
        colorFilename=str(table),
        addAlpha=True,
        creationOptions=["COMPRESS=DEFLATE", "TILED=YES"],
    )
    gdal.Translate(
        str(mbt),
        str(rgba),
        format="MBTiles",
        creationOptions=["TILE_FORMAT=PNG", f"NAME={name}", "RESAMPLING=NEAREST"],
    )
    ds = gdal.Open(str(mbt), gdal.GA_Update)
    ds.BuildOverviews("AVERAGE", overview_levels(minzoom, maxzoom))
    ds = None
    mbtiles_to_pmtiles(str(mbt), str(dst), maxzoom)
    if not keep:
        for p in (merc, rgba, mbt, table):
            p.unlink(missing_ok=True)


def step_canopy(cfg: Settings, eng, out: Path) -> dict:
    """CHM -> coloured PNG tiles; max resampling keeps thin crowns at the web cell."""
    w = cfg.web
    chm = grid_dir(cfg) / "bronx_chm.tif"
    if not chm.exists():
        raise RuntimeError(f"{chm} missing; run `rooftree grid mosaic`")
    dst = out / "canopy.pmtiles"
    raster_pmtiles(
        chm,
        dst,
        color_table(w.canopy_breaks_m, w.canopy_colors),
        "max",
        w.canopy_minzoom,
        w.canopy_maxzoom,
        "Bronx canopy height",
        out / "work",
        w.keep_work,
    )
    return {"mb": round(dst.stat().st_size / 1e6, 1)}


def step_shade(cfg: Settings, eng, out: Path) -> dict:
    """Shade class rasters per sun position -> PNG PMTiles + shade.json for the sun dial."""
    from rooftree.shade import BUILDING, TREE, make_shade

    w = cfg.web
    sdir = out / "shade"
    sdir.mkdir(exist_ok=True)
    snaps = make_shade(cfg, eng, out)
    table = color_table([BUILDING, TREE], w.shade_colors, w.shade_alpha)
    total = 0.0
    for s in snaps:
        dst = sdir / f"shade_{s['id']}.pmtiles"
        raster_pmtiles(
            Path(s.pop("tif")),
            dst,
            table,
            "mode",
            w.shade_minzoom,
            w.shade_maxzoom,
            f"Bronx shade {s['date']} {s['time']}",
            out / "work",
            w.keep_work,
        )
        s["file"] = f"shade/{dst.name}"
        total += dst.stat().st_size / 1e6
        print(f"  {dst.name}: {dst.stat().st_size / 1e6:.1f} MB")
    if not w.keep_work:
        for s in snaps:
            (out / "work" / f"shade_{s['id']}.tif").unlink(missing_ok=True)
    index = {"tz": w.shade_tz, "minzoom": w.shade_minzoom, "snapshots": snaps}
    (sdir / "shade.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return {"snapshots": len(snaps), "mb": round(total, 1)}


def step_tracts(cfg: Settings, eng, out: Path) -> dict:
    tol = cfg.web.tract_simplify_m
    tracts = read(eng, TRACTS, {"tol": tol})
    write_geojson(out / "tracts.geojson", tracts)
    write_geojson(out / "bronx.geojson", read(eng, BOUNDARY, {"tol": tol}))
    return {"tracts": len(tracts), "kb": round((out / "tracts.geojson").stat().st_size / 1e3)}


def step_summary(cfg: Settings, eng, out: Path) -> dict:
    from sqlalchemy import text

    q = {
        "land_km2": "SELECT sum(land_m2) / 1e6 FROM results.tract_canopy",
        "canopy_pct": "SELECT 100 * sum(canopy_m2) / sum(land_m2) FROM results.tract_canopy",
        "buildings": "SELECT count(*) FROM results.roof_buildings",
        "faces": "SELECT count(*) FROM geom.roof_faces",
        "usable_faces": "SELECT count(*) FROM results.roof_solar WHERE usable",
        "panel_km2": "SELECT sum(usable_m2) / 1e6 FROM results.roof_solar WHERE usable",
        "gwh_year": "SELECT sum(kwh_year) / 1e6 FROM results.roof_solar WHERE usable",
        "gwh_year_no_trees": "SELECT sum(kwh_year_no_trees) / 1e6 FROM results.roof_solar "
        "WHERE usable",
        "conflict_faces": "SELECT count(*) FROM results.conflict_faces",
        "severe_faces": "SELECT count(*) FROM results.conflict_faces WHERE level = 'severe'",
        "mwh_lost": "SELECT sum(kwh_lost) / 1e3 FROM results.conflict_faces",
        "crowns": "SELECT count(*) FROM geom.crowns",
        "removed_crowns": "SELECT count(*) FROM results.crown_role WHERE removed",
        "main_shaders": "SELECT count(*) FROM results.crown_role WHERE main_shader",
    }
    s: dict = {"built": date.today().isoformat(), "lidar": "2017", "imagery": [2017, 2022]}
    with eng.connect() as con:
        for k, sql in q.items():
            v = con.execute(text(sql)).scalar()
            s[k] = round(float(v), 2) if v is not None else None
        s["classes"] = {
            r[0]: {"tracts": r[1], "people": int(r[2] or 0)}
            for r in con.execute(
                text(
                    "SELECT tract_class, count(*), sum(population) FROM results.tract_conflict "
                    "GROUP BY 1 ORDER BY 1"
                )
            )
        }
        b = con.execute(
            text(
                "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM "
                "(SELECT ST_Extent(ST_Transform(geom, 4326)) AS e FROM raw.boundary) x"
            )
        ).one()
    s["bounds"] = [round(float(v), 5) for v in b]
    path = out / "summary.json"
    path.write_text(json.dumps(s, indent=1), encoding="utf-8")
    return {"keys": len(s)}


def step_showcase(cfg: Settings, eng, out: Path) -> dict:
    """COPC clip around the showcase point, in the source CRS (noise dropped)."""
    import geopandas as gpd
    import pdal
    from pyproj import Transformer
    from shapely.geometry import box
    from sqlalchemy import text

    w, crs = cfg.web, cfg.area.crs
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(
        w.showcase_lon, w.showcase_lat
    )
    bounds = square(x, y, w.showcase_size_m)
    index = gpd.read_postgis(
        "SELECT filename, geom FROM raw.lidar_index", eng, geom_col="geom"
    ).to_crs(crs)
    files = sorted(index[index.intersects(box(*bounds))]["filename"])
    files = [str(cfg.paths.laz / f) for f in files if (cfg.paths.laz / f).exists()]
    if not files:
        raise RuntimeError("no LiDAR files under the showcase area")

    dst = out / "showcase.copc.laz"
    dst.unlink(missing_ok=True)
    stages = [
        {
            "type": "readers.copc",
            "filename": f,
            "bounds": bounds_str(bounds, f"EPSG:{crs}"),
            "tag": f"r{i}",
        }
        for i, f in enumerate(files)
    ]
    stages += [
        {"type": "filters.merge", "inputs": [f"r{i}" for i in range(len(files))]},
        # 7 low noise, 18 high noise
        {"type": "filters.range", "limits": "Classification![7:7],Classification![18:18]"},
        {"type": "writers.copc", "filename": str(dst), "forward": "all"},
    ]
    n = pdal.Pipeline(json.dumps(stages)).execute()
    with eng.connect() as con:
        conflicts = con.execute(
            text(
                "SELECT count(*) FROM results.conflict_faces c "
                "JOIN geom.roof_faces f USING (bid, face_id) "
                "WHERE ST_Intersects(f.geom, ST_MakeEnvelope(:x0, :y0, :x1, :y1, :crs))"
            ),
            {"x0": bounds[0], "y0": bounds[1], "x1": bounds[2], "y1": bounds[3], "crs": crs},
        ).scalar()
    return {
        "points": int(n),
        "files": len(files),
        "conflict_faces": int(conflicts),
        "mb": round(dst.stat().st_size / 1e6, 1),
    }


STEP_FUNCS = {
    "roofs": step_roofs,
    "trees": step_trees,
    "canopy": step_canopy,
    "tracts": step_tracts,
    "summary": step_summary,
    "showcase": step_showcase,
    "shade": step_shade,
}


def make_export(cfg: Settings, only: list[str] | None = None) -> dict:
    from rooftree import db

    eng = db.engine(cfg.db)
    out = out_dir(cfg)
    res: dict = {"dir": str(out)}
    for name in only or STEPS:
        t0 = time.time()
        print(f"{name} ...")
        r = STEP_FUNCS[name](cfg, eng, out)
        r["seconds"] = round(time.time() - t0, 1)
        res[name] = r
    log_run(eng, "export", {"steps": only or STEPS, **{k: v for k, v in res.items() if k != "dir"}})
    return res
