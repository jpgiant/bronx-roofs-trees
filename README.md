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

The canopy model needs PyTorch with CUDA and segmentation-models-pytorch (in
`environment.yml`; about 3 GB). For an existing env:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install segmentation-models-pytorch
```

pip PyTorch ships its own OpenMP (libiomp5md.dll) next to conda-forge's libomp.dll; on
Windows this stops Python with `OMP: Error #15`. Allow both for this env only:

```
conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE
```

## Pipeline

```
rooftree ingest              # boundary, LiDAR index, buildings, structures, trees, tracts, HVI, weather, NAIP catalogue
rooftree lidar               # COPC tiles to data/raw/laz
rooftree grid tiles          # per-tile ground, surface and multi-return rasters
rooftree grid mosaic         # data/grid/bronx_{dtm,dsm,ndsm,chm}.tif (COG, EPSG:6538, 0.5 m)
rooftree roofs               # roof faces per building -> geom.roof_faces
rooftree solar               # yearly kWh per face, with and without trees -> results.roof_solar
rooftree trees               # treetops, crowns, tract canopy and priority -> results.tract_stats
rooftree ingest --only landcover   # NYC 2017 land cover (6 in) clipped -> data/landcover
rooftree ml lc-check         # CHM canopy vs land cover -> results.tract_landcover
rooftree ml naip             # NAIP 2017 mosaic on the project grid -> data/ml/naip_2017.tif
rooftree ml labels           # LiDAR canopy labels + train/val/test blocks -> ml.blocks
rooftree ml train            # U-Net on the train blocks -> data/ml/models/unet_2017.pt
rooftree ml predict          # canopy probability -> data/ml/canopy_2017_prob.tif
rooftree ml evaluate         # thresholds on val, scores on test -> results.ml_scores, canopy_2017.tif
rooftree ml naip --year 2022 # later year on the same grid
rooftree ml predict --year 2022
rooftree ml change           # 2017 vs 2022 per cell and tract -> results.tract_canopy_change
rooftree ingest --only canopy2021  # 2021 NYC land cover + 2017-2021 canopy change (reference)
rooftree ml ref              # 2022 map and change vs the 2021 reference
rooftree ml points           # check points to mark in QGIS; then: rooftree ml points --score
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

### Trees and equity

Treetops are local maxima of the CHM smoothed with a 0.75 m Gaussian, searched in a
square window whose radius grows with height (2 m + 0.16 x height, 2-6 m); tops lower
than 3 m are ignored. Crowns grow from the tops by watershed on the inverted CHM inside
canopy cells. A crown belongs to the 500 m tile that holds its top (20 m read margin).

Street-tree check: NYC Parks tree points inside the Bronx (full, living, planted before
May 2017 where those fields exist) are compared four ways: a treetop within 3 m of the
trunk point, a crown polygon within 3 m (canopy seen at or beside the trunk; the headline
figure), the point inside a crown, and the point in a crown that also holds another trunk
point (neighbouring trees merged). Trunk points sit at the tree pit while crowns lean over
the street, so the strict inside-crown share is lower: of the large trees (24 in and over)
outside any crown, 97% had CHM canopy within 3 m (QGIS zonal check, 2026-12-08). DBH classes
are trunk diameters at breast height in inches (6 in = 15 cm, 12 in = 30 cm, 24 in = 61 cm).

`results.tract_stats` (one row per Census tract, clipped to the borough boundary):
land and canopy share from the CHM, crowns, street trees, median household income and
population (ACS 2020-2024), heat vulnerability (HVI 2020, area-weighted from ZIP areas),
and roof solar from `results.building_solar` (buildings assigned by an inner point).

Planting priority = mean of three percentile ranks across ranked tracts: HVI, 1 - canopy,
1 - income (equal weights). Tracts with fewer than 100 residents or no income are not
ranked. The NYC HVI already includes green space and poverty, so both count partly twice;
the run reports how many of the top 20 priority tracts are in the highest HVI class (5).
`--stats-only` rebuilds the tract tables without redoing the crowns.

Full run (562 tiles, 5.1 min; stats 4.0 min): 262,310 treetops, mean height 14.0 m;
canopy 21.1% of 110.0 km2 land in 361 tracts.

| Street trees (DBH) | Points | Top within 3 m | Crown within 3 m | Inside crown | Shared crown |
|---|---|---|---|---|---|
| under 6 in | 21,320 | 34.4% | 72.3% | 40.7% | 16.0% |
| 6-12 in | 40,387 | 49.5% | 91.2% | 55.2% | 18.0% |
| 12-24 in | 38,053 | 38.7% | 98.6% | 56.3% | 21.6% |
| 24 in and over | 14,209 | 24.9% | 98.5% | 54.8% | 26.3% |
| all (incl. 12 unknown) | 113,981 | 40.0% | 91.0% | 52.8% | 19.9% |

7,796 of 45,319 crowns that hold a street-tree point hold two or more.

Tracts: 339 of 361 ranked. Canopy vs median income Spearman rho 0.22 (weak); priority vs
HVI rho 0.66; all top 20 priority tracts are HVI class 5 (as are 202 of the 339 ranked).

Known limits: touching crowns are often merged into one polygon or split unevenly, so
crown counts are "detected crowns", not trees; separated trees get one polygon each. A
wide crown has one peak, often metres from the trunk, so treetop matching undercounts
large trees. Young trees under 3 m in 2017 are not detected. Street-tree points are a
2026 layer filtered back to 2017, so trees removed before 2026 are missing from the check.
The priority score leans on HVI because HVI already holds green space and poverty.

### Canopy model inputs

NAIP tiles of one year are downloaded from Planetary Computer and warped (bands 1-4: red,
green, blue, NIR; bilinear at the same pixel size, average when the source is finer) onto one EPSG:6538 grid at the NAIP pixel size; the training
year sets the grid and later years reuse it cell for cell. NAIP 2017 for New York is 1 m
(11 tiles, flown 9 Aug - 10 Sep 2017), so the model works at 1 m and newer 0.6 m years are
averaged to 1 m (NAIP 2022: 0.6 m, flown 19 Jul and 15 Sep 2022 in two parts). Only
the New York flight is used (`naip_state`): New Jersey flies the
same edge tiles on other dates.

Labels on that grid: 1 where at least half of a NAIP cell is CHM canopy, 0 otherwise,
255 = ignore: the 1.5 m ring around building footprints and bridges grown by 2 m (canopy
removed there in the CHM on purpose), cells less than half covered by the CHM, no image,
and outside the borough.

`ml.blocks`: 1 km blocks with at least 10% land in the borough, ranked by canopy share
into five strata; each stratum is split 70/15/15 into train, val and test (seed 42), so
all three sets hold leafy and bare areas and test blocks are never seen in training.
Blocks are plain squares, so edge blocks reach over the Harlem River and into Manhattan;
cells there are 255 and do not count. Training chips are cut fully inside one block, so
no chip spans two splits.

`ml lc-check` compares the CHM canopy with the NYC 2017 land cover (6 in, UVM Spatial
Analysis Lab, 98% overall accuracy) on the 0.5 m CHM grid: a cell is land cover canopy
when at least half of it is class 1. The land cover was built from the same 2017 LiDAR
plus 2016 imagery, maps canopy from 8 ft (2.4 m) and keeps crowns that overhang roofs
and roads, so it is a strong check of the CHM rules but not an independent survey.

Results (110.0 km2 land, 0.5 m cells):

| Check | Value |
|---|---|
| Canopy share, CHM / land cover | 21.1% / 24.8% |
| Precision / recall (CHM vs land cover) | 89.2% / 75.8% |
| IoU / F1 | 69.4% / 81.9% |
| Cells per 100 land cells: both / CHM only / land cover only / neither | 18.8 / 2.3 / 6.0 / 72.9 |
| Tract canopy %, Pearson r (361 tracts) | 0.994 |
| Tract canopy %, mean absolute difference | 3.2 points |

The CHM is conservative: what it calls canopy is nearly always canopy in the land cover,
but it misses about a quarter of it, mostly crowns over roofs and roads (removed on purpose
by the footprint ring) and low trees under 2-3 m. Tract rankings are almost the same.

Labels (`data/ml/labels_2017.tif`, 1 m): 216.7 M cells, 57.0% ignore (about 49 points of
that is outside the borough, so about 85% of borough land is labelled), canopy 26.5% of
labelled cells. Blocks: train 99 (canopy 26.9%), val 20 (24.4%), test 20 (26.3%).

### Canopy model

U-Net (segmentation-models-pytorch) with a ResNet-34 encoder pretrained on ImageNet; the
NIR input channel starts from the RGB weights. Inputs are NAIP bands 1-4 scaled by the
mean and std of the train blocks.

- Training: 256 x 256 chips at random positions inside train blocks (chips with < 20%
  labelled cells skipped), weighted by labelled cells per block; flips, 90 degree turns and
  per-band gain/offset jitter (+-15%); BCE + Dice loss with 255 ignored; AdamW 1e-3 with
  cosine decay, batch 8, mixed precision; 2,000 chips per epoch, up to 40 epochs, stop
  after 8 without a better val IoU. Per-epoch log: `data/ml/models/unet_2017_log.csv`.
- Validation: fixed 4 x 4 chip grid per val block, IoU at 0.5 picks the checkpoint.
- Prediction: 1,024 px windows read with a 64 px margin (cropped after), so window edges
  have context and no seams; cells outside the borough or without image are no-data.
  Probability stored as percent (0-100).
- Evaluation: thresholds for the U-Net and for NDVI (baseline) chosen on val blocks by
  IoU, then scored once on test blocks against the LiDAR labels and against the NYC 2017
  land cover (cells with >= 50% land cover canopy). The LiDAR labels are also scored
  against the land cover (on their labelled cells), as a yardstick for what they can teach.

Results (RTX 3050 Laptop 4 GB, 40 epochs in 21.6 min; prediction 0.5 min, evaluation 0.5 min):

```mermaid
xychart-beta
    title "Validation IoU per epoch (%)"
    x-axis "Epoch" 1 --> 40
    y-axis "IoU (%)" 50 --> 70
    line [52.6, 59.2, 59.3, 60.3, 62.3, 62.9, 63.8, 63.9, 63.0, 64.4, 64.1, 64.6, 65.5, 63.8, 65.7, 65.6, 64.7, 64.8, 65.3, 65.7, 65.7, 65.2, 66.4, 67.1, 66.6, 67.0, 67.9, 67.5, 67.4, 67.4, 68.2, 68.3, 68.3, 68.4, 67.9, 68.3, 68.4, 68.5, 68.3, 68.1]
```

```mermaid
xychart-beta
    title "Loss per epoch"
    x-axis "Epoch" 1 --> 40
    y-axis "BCE + Dice" 0.4 --> 0.8
    line [0.704, 0.648, 0.627, 0.602, 0.594, 0.581, 0.558, 0.565, 0.561, 0.547, 0.54, 0.547, 0.535, 0.536, 0.533, 0.53, 0.519, 0.522, 0.518, 0.508, 0.511, 0.509, 0.504, 0.502, 0.495, 0.495, 0.493, 0.495, 0.49, 0.489, 0.482, 0.484, 0.479, 0.477, 0.479, 0.479, 0.474, 0.476, 0.472, 0.475]
    line [0.788, 0.63, 0.617, 0.618, 0.575, 0.562, 0.547, 0.551, 0.546, 0.532, 0.531, 0.527, 0.516, 0.539, 0.517, 0.517, 0.525, 0.523, 0.518, 0.508, 0.509, 0.511, 0.502, 0.491, 0.498, 0.49, 0.477, 0.481, 0.486, 0.485, 0.473, 0.471, 0.472, 0.469, 0.497, 0.474, 0.469, 0.467, 0.477, 0.48]
```

Lines: train loss (first series) and validation loss (second). Validation loss starts
higher at epoch 1, then sits at or just below train loss (train chips are augmented, so
harder); the two fall together, so no overfitting.
Best checkpoint: epoch 38, val IoU 68.5% at 0.5.

Test blocks (20 blocks never used for training or choices), thresholds picked on val:
U-Net 0.42, NDVI 0.43.

| Model | Reference | IoU | Precision | Recall | F1 |
|---|---|---|---|---|---|
| U-Net | LiDAR labels | 68.8 | 75.2 | 88.9 | 81.5 |
| NDVI | LiDAR labels | 52.8 | 63.8 | 75.5 | 69.1 |
| U-Net | Land cover 2017 | **75.3** | 80.8 | 91.7 | 85.9 |
| NDVI | Land cover 2017 | 59.1 | 70.4 | 78.8 | 74.3 |
| LiDAR labels | Land cover 2017 | 74.8 | 87.8 | 83.5 | 85.6 |

```mermaid
xychart-beta
    title "Test IoU against the NYC 2017 land cover (%)"
    x-axis ["NDVI", "LiDAR labels", "U-Net"]
    y-axis "IoU (%)" 0 --> 100
    bar [59.1, 74.8, 75.3]
```

- The U-Net beats the NDVI baseline by 16 points: NDVI cannot separate lawns, fields and
  cemeteries from trees.
- Against the land cover the U-Net scores as high as its LiDAR labels, with the opposite
  error: the labels are conservative (precision 87.8, recall 83.5), the U-Net generous
  (precision 80.8, recall 91.7). The U-Net row also includes the building-edge cells the
  labels leave out.
- Canopy in `canopy_2017.tif`: 28.1% of the borough, against 24.8% in the land cover and
  21.1% in the CHM (recall / precision = 1.13). Likely causes: mixed 1 m pixels at crown
  edges, late-summer leaf-on imagery, shadows on grass. Borough canopy figures use the CHM
  or the land cover; the model is used for change, where the same bias applies to both
  years.
- QGIS check: lawns, meadows, sports fields and roads are left out; the only false canopy
  seen is thin streaks on open lawns (shadows of posts and poles). Street trees are
  picked up. Crown edges come out slightly rounded and wide, and small gaps inside forest
  are filled, the likely source of the extra canopy.

### Canopy change

The two U-Net maps are compared after the same clean-up: holes under 25 m2 inside canopy
filled (shadowed gaps between crowns), patches under 10 m2 dropped. Lost and gained
patches under 50 m2 count as unchanged.

- NAIP 2022 is flown at 0.6 m and averaged to 1 m, so its crowns are crisper than the
  native 1 m NAIP 2017; the model draws tighter crowns and opens crown gaps on 2022.
  Part of the raw difference is therefore imagery, not trees.
- Noise floor: canopy lost deep inside 2017 forest (>= 30 m from its edge) and canopy
  gained deep inside 2017 open ground are taken as artefacts; their rates give the change
  each tract would show from noise alone (`noise_pts`), and `adjusted_pts` is the change
  beyond it. A tract counts as changed when `adjusted_pts` is at least 2 points.
- Outputs: `results.tract_canopy_change`; `data/ml/canopy_change_2017_2022.tif`
  (0 none, 1 kept, 2 lost, 3 gained); `data/ml/canopy_share_change_2017_2022.tif`
  (10 m cells, change in percent points).
- Checks: the 2022 map and the change map against the 2021 NYC land cover and its
  2017-2021 canopy change (TNC / UVM SAL, 6 in); 200 random points (50 per change class)
  marked by hand on NAIP 2017 and 2022.

First results (provisional, before the reference check):

| | 2017 | 2022 |
|---|---|---|
| NAIP pixel | 1 m native | 0.6 m, averaged to 1 m |
| Prediction time | 0.5 min | 0.8 min |
| U-Net canopy (after clean-up) | 28.1% | 25.4% |

- Raw change -2.67 points; lost patches 6.03 km2, gained 2.94 km2.
- Stable forest interior lost 3.57% and stable open interior gained 1.15%; noise floor
  -0.17 points, adjusted change -2.5 points; 191 of 361 tracts lose beyond the 2-point
  band, 6 gain. Top-20 priority tracts -1.57 points, others -2.82.
- Not yet taken as tree loss. In QGIS, 2017 street-tree crowns are drawn larger than the
  trees and 2022 crowns match NAIP 2022; forests are speckled with crown gaps in 2022.
  The interior noise floor cannot see this edge effect, the loss is spread over most
  tracts, and it grows with the amount of canopy: the signs of an imagery shift rather
  than removals. The 2017-2021 TNC change map (LiDAR in both years) is the deciding check.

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
| Land cover | NYC Open Data, UVM SAL (6 in) | LiDAR May 2017, imagery 2016 |
| Aerial imagery | NAIP via Planetary Computer, NY flight, 1 m in 2017, 0.6 m in 2022 | 9 Aug-10 Sep 2017 (labels); 19 Jul and 15 Sep 2022 (update) |
| Land cover 2021 and canopy change 2017-2021 | TNC / UVM SAL on Zenodo (6 in, CC BY-NC-SA 4.0) | LiDAR and imagery 2021, imagery 2022 |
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
