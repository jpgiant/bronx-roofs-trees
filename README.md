# Bronx Roofs and Trees

Rooftop solar potential and tree canopy for the Bronx, New York, from the 2017 NYC topobathymetric LiDAR survey (NOAA Digital Coast copy, COPC).

## Setup

Requirements: Miniforge, PostgreSQL 18 with PostGIS.

```
conda env create -f environment.yml
conda activate rooftree
pip install -e . --no-deps
copy .env.example .env
rooftree db init
pytest -q
```

Settings live in `config/settings.toml`; credentials in `.env`.

## Pipeline

```
rooftree ingest              # boundary, LiDAR index, buildings, structures, trees, tracts, HVI, weather, NAIP catalogue
rooftree lidar               # COPC tiles to data/raw/laz
rooftree grid tiles          # per-tile ground, surface and multi-return rasters
rooftree grid mosaic         # data/grid/bronx_{dtm,dsm,ndsm,chm}.tif (COG, EPSG:6538, 0.5 m)
```

`grid mosaic --keep-work` keeps the gap-filled DTM/DSM in `data/grid/work`; a later
`--reuse-fill` run skips the fill (37 min -> 9 min).

Heights are NAVD88 metres. CHM cells are canopy when:

- height 2-45 m above ground, multi-return share >= 0.2 (3x3 mean)
- outside building footprints (+1.5 m) and bridges, viaducts and overpasses (+2 m, NYC Planimetrics 2022)
- height std >= 0.4 m over 5x5 tall cells (flat decks and ramps fail)
- thin features (< 2.5 m wide, > 5 m above surroundings: cables, balconies) are lowered first
- patches < 10 m2 are dropped unless within 2 m of a NYC Parks tree point

Result: canopy 21.1 % and buildings 19.5 % of 110.2 km2 of land.

Known limits: canopy is as of May-July 2017 (partly leaf-off); 1-2 m slivers remain
where building footprints are offset from the LiDAR roofs by more than 1.5 m.

## Layout

```
config/     settings.toml
sql/        database setup and views
src/        rooftree package and CLI
tests/      pytest (offline by default; -m db for database tests)
data/       raw, work and out (not in git)
```
