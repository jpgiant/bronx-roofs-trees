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

### How the canopy rules were tuned

Tiles were built once (71.5 min); each row is a mosaic rerun checked in QGIS
against the NYS 2018 aerial.

| Run | Seen in QGIS | Change | Canopy |
| --- | --- | --- | --- |
| 1 | rims on building edges, fence and kerb lines, elevated subway deck | base rule: height >= 2 m, multi-return share >= 0.2, outside footprints | 33.7 % |
| 2 | bridge trusses, small specks along roads and riverbanks | footprints +1.5 m, roughness test, 3x3 opening, patches < 4 m2 dropped | 21.9 % |
| 3 | CHM max 110 m: tower balconies, cable line at a bridge end | bridge/viaduct mask (414 polygons, +2 m), patches < 10 m2 dropped unless near a street tree | 21.3 % |
| 4 | slivers at a few offset building edges | thin-feature filter, 45 m cap | 21.1 % |

The point outlier filter (about 70 % of tile time) was replaced by a raster despike
(3x3 median, 3 m).

### Assumptions

- Classes 1, 2, 10 and 17 describe the land surface; noise, water, bathymetry and overlap classes are dropped.
- The survey has no building or vegetation classes; trees are separated by rules (tall, split returns, rough top, not on a mapped building or bridge).
- Building footprints and 2022 transport structures line up with the 2017 LiDAR within 1.5-2 m.
- Bronx trees stay under 45 m (measured forest crowns in Van Cortlandt and Pelham Bay: 36-38 m).
- Canopy patches under 10 m2 are noise unless a mapped street tree stands within 2 m.
- Ground gaps up to 150 m (under large buildings) are interpolated; DSM gaps over 2 m take the ground height.

### Known limits

- Canopy is as of May-July 2017 (about half leaf-off); sites cleared since still show 2017 trees.
- 1-2 m slivers remain where footprints are offset from the LiDAR roofs by more than 1.5 m;
  a wider buffer would cut real crowns next to buildings.
- Heights stay at 2017; the NAIP-based update maps canopy extent only.

## Layout

```
config/     settings.toml
sql/        database setup and views
src/        rooftree package and CLI
tests/      pytest (offline by default; -m db for database tests)
data/       raw, work and out (not in git)
```
