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
rooftree roofs               # roof faces per building -> geom.roof_faces
rooftree solar               # yearly kWh per face, with and without trees -> results.roof_solar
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

### Roof faces

Roof cells are DSM cells inside each footprint shrunk by 0.5 m, at least 2 m above
ground and with a multi-return share of 0.5 or less (trees over roofs). Faces come from
repeated RANSAC plane fits (Open3D, 15 cm tolerance), split into connected pieces of at
least 5 m2, then refit by least squares for slope, aspect (downhill bearing, none below
5 degrees) and fit error. Buildings are grouped into 500 m tiles; finished tiles are
skipped on the next run (`--restart` clears them). Touching faces that share one plane
(joint fit error <= 8 cm) are merged, faces narrower than 1.5 m are dropped, and buildings
built after the 2017 survey are skipped.

Full run (474 tiles, 27 min): 202,427 faces, 12.93 km2 of roof face area, 83.2% of it
flat (60.5% of faces), median fit error 5.6 cm.

| Building status | Buildings | Median footprint m2 | Footprint km2 |
|---|---|---|---|
| faces | 96,692 | 99 | 20.62 |
| no_plane | 3,905 | 32 | 0.18 |
| small | 1,531 | 26 | 0.05 |
| after_survey | 1,323 | 239 | 0.76 |
| no_roof | 1,025 | 26 | 0.03 |

Known limits: buildings without faces are mostly backyard garages and sheds under 40 m2
(low roofs, slightly offset footprints, tree cover), about 1.2% of footprint area.
Buildings built after 2017 (3.5% of footprint area) have no LiDAR roof. 14 faces
(255 m2) steeper than 60 degrees are wall slivers on curved buildings and fall out of
the solar slope limit.

### Solar

Each roof face is sampled every 2 m. From every sample point (0.3 m above the roof) a
horizon is traced in 36 directions up to 150 m over two surfaces: the DSM, and the DSM
with canopy cells set to ground. Cells on or below the face's own plane do not count.
Hourly sun positions from the PVGIS TMY file (pvlib) are compared with both horizons:
the sun is blocked when its elevation is below the horizon in its direction. Light on
the face = direct light (cosine of the incidence angle, zero when blocked) + sky light
(isotropic, scaled by the open share of the sky) + ground reflection (albedo 0.2).

- Trees block all direct light May-October and half of it November-April (bare branches).
- Usable faces: slope <= 45 degrees, >= 10 m2, flat or facing within 90 degrees of south.
- Panel area: 70% of a flat face (panels laid flat, row gaps, setbacks), 85% of a sloped face.
- Electricity: 20% module efficiency, 14% system losses.
- Buildings built after 2017 are `not_assessed` in `results.building_solar`.

`results.roof_solar_map` joins the values to the face polygons for QGIS (`id` is unique).

Full run (485 tiles, 4.6 min, TMY GHI 1,460 kWh/m2/yr): 136,173 of 202,427 faces usable,
8.23 km2 of panels, 1,770 GWh/yr with trees and 1,775 GWh/yr without (tree loss 0.29%).
Median usable face 1,299 kWh/m2/yr against 1,460 open sky; 861 usable faces lose 10% or
more to trees, mostly houses with crowns on their south side.

| Face class | Faces | Map area m2 |
|---|---|---|
| usable | 136,173 | 11,483,141 |
| north-facing | 38,366 | 1,216,251 |
| under 10 m2 | 26,642 | 203,960 |
| steeper than 45 degrees | 1,246 | 30,793 |

Known limits: crowns within 1.5 m of a footprint are not in the CHM (wall-sliver rule), so
their shade counts as building shade and tree loss is a lower bound. Roof cells under
overhanging crowns were dropped in roof fitting, so the most shaded roof parts have no
face. Panels on flat roofs are modelled lying flat; tilted racks would yield more.

## Data vintages

| Dataset | Source | Date |
|---|---|---|
| LiDAR (topobathy, COPC) | NOAA Digital Coast 9306 / NYC 2017 | May-Jul 2017 |
| Building footprints | NYC Open Data (live layer) | current, pulled 2026-12 |
| Street tree points | NYC Parks Forestry (live layer) | current, pulled 2026-12 |
| Transport structures | NYC Planimetrics | 2022 |
| Borough and tract boundaries | Census TIGER | 2020 |
| Tract income | ACS 5-year | 2020-2024 |
| Heat Vulnerability Index | NYC DOHMH, by ZIP code area (ZCTA) | 2020 |
| Weather (TMY) | PVGIS TMY (EU JRC), Bronx centre 40.85 N, 73.86 W | typical months from a multi-year record |
| NAIP imagery | Planetary Computer STAC (catalogue only) | 2017, 2019, 2022 full; 2024 partial; 2025 one tile |
| Visual check ortho | NYS orthos (XYZ) | spring 2018 |

Footprints and tree points are newer than the LiDAR. Buildings with construction_year after 2017 are skipped in roof fitting, and tree points only rescue small canopy patches that already exist in the 2017 CHM.

## Layout

```
config/     settings.toml
sql/        database setup and views
src/        rooftree package and CLI
tests/      pytest (offline by default; -m db for database tests)
data/       raw, work and out (not in git)
```
