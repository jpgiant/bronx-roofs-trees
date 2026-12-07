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
rooftree ingest              # boundary, LiDAR index, buildings, trees, tracts, HVI, weather, NAIP
rooftree lidar               # COPC tiles to data/raw/laz
rooftree grid tiles          # per-tile ground, surface and multi-return rasters
rooftree grid mosaic         # data/grid/bronx_{dtm,dsm,ndsm,chm}.tif (COG, EPSG:6538, 0.5 m)
```

Heights are NAVD88 metres. CHM = nDSM where height >= 2 m, outside building
footprints and with multi-return share >= 0.2 (filters out elevated rail, walls and vehicles).

## Layout

```
config/     settings.toml
sql/        database setup and views
src/        rooftree package and CLI
tests/      pytest (offline by default; -m db for database tests)
data/       raw, work and out (not in git)
```
