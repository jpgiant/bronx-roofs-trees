# Bronx Roofs and Trees

Rooftop solar potential and tree canopy for the Bronx, New York, from the 2017 NYC topobathymetric LiDAR survey (NOAA Digital Coast copy, COPC).

Live map: https://bronxroofstrees.pages.dev

![Whole Bronx: rooftop sun on the left, tree canopy on the right](docs/img/site-overview.png)

## System design

```mermaid
flowchart LR
    subgraph Sources
        NOAA[NOAA Digital Coast<br/>2017 LiDAR, COPC on S3]
        NYC[NYC Open Data<br/>footprints, street trees,<br/>structures, land cover 2017]
        CEN[Census ACS + TIGER,<br/>NYC HVI 2020]
        PV[PVGIS TMY weather]
        NAIP[NAIP 2017 + 2022<br/>Planetary Computer STAC]
        TNC[TNC 2021 land cover<br/>reference, checks only]
    end
    subgraph Rasters["Rasters, data/"]
        LAZ[(284 COPC tiles<br/>17 GB)]
        GRID[(DTM, DSM, nDSM, CHM<br/>0.5 m COG)]
        ML[(NAIP mosaics, labels,<br/>canopy 2017 + 2022)]
    end
    subgraph GPU["Laptop GPU"]
        UNET[U-Net, ResNet-34<br/>PyTorch + smp]
    end
    subgraph PostGIS["PostgreSQL 18 + PostGIS"]
        RAW[(raw: inputs)]
        GEOM[(geom: roof faces,<br/>treetops, crowns)]
        RES[(results: solar, tracts,<br/>crown change, conflict)]
    end
    subgraph Outputs
        WEB[data/web: PMTiles,<br/>GeoJSON, COPC clip,<br/>shade snapshots]
        R2[Cloudflare R2]
        SITE[MapLibre site on<br/>Cloudflare Pages]
        EPT[Eptium 3D viewer]
        QGIS[QGIS checks]
    end
    NOAA -->|rooftree lidar| LAZ
    NYC & CEN & PV -->|rooftree ingest| RAW
    LAZ -->|rooftree grid<br/>PDAL| GRID
    GRID & RAW -->|rooftree roofs<br/>RANSAC, Open3D| GEOM
    GEOM -->|rooftree solar<br/>pvlib, horizons| RES
    GRID -->|rooftree trees<br/>watershed| GEOM
    NAIP -->|rooftree ml naip| ML
    GRID -->|ml labels| ML
    ML -->|ml train| UNET
    UNET -->|ml predict| ML
    ML & GEOM -->|ml crowns| RES
    TNC -.->|ml ref| RES
    RES -->|rooftree conflict| RES
    RES & GRID & LAZ -->|rooftree export| WEB
    RES --> QGIS
    WEB -->|rclone| R2
    R2 --> SITE
    R2 --> EPT
    SITE -->|3D link| EPT
```

LiDAR becomes surface rasters (DTM, DSM, CHM); roof faces, solar, crowns and tract figures
live in PostGIS; a U-Net trained on 2017 aerial imagery with LiDAR labels maps canopy in
2017 and 2022 for the per-crown change; `rooftree export` turns the results into static
files served from R2 to the site. Each step is described in the sections below.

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

The canopy model needs PyTorch with CUDA and segmentation-models-pytorch (about 3 GB),
kept out of `environment.yml` so the CI stays small:

```
pip install -r requirements-ml.txt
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
rooftree ml train            # U-Net on the train blocks -> data/ml/models/unet_2017_aug.pt
rooftree ml predict          # canopy probability -> data/ml/canopy_2017_prob.tif
rooftree ml evaluate         # thresholds on val, scores on test -> results.ml_scores, canopy_2017.tif
rooftree ml naip --year 2022 # later year on the same grid
rooftree ml predict --year 2022
rooftree ml calibrate        # optional: 2022 threshold matched on street trees (not used)
rooftree ml change           # pixel change per cell and tract -> results.tract_canopy_change (check only)
rooftree ingest --only canopy2021  # 2021 NYC land cover + 2017-2021 canopy change (reference)
rooftree ml ref              # 2022 map and change vs the 2021 reference
rooftree ml crowns --ref     # per LiDAR crown: kept / thinned / possible / removed -> results.crown_change
rooftree ml crowns-tune      # crown rules: picked on val blocks, scored on test blocks
rooftree ml crown-check      # 50 removed + 50 possible crowns to mark in QGIS; then: --score
rooftree ml points           # check points to mark in QGIS; then: rooftree ml points --score
rooftree conflict            # trees shading good solar roofs, tract classes -> results.tract_conflict
rooftree export              # web files -> data/web (PMTiles, GeoJSON, summary, LiDAR showcase, shade snapshots)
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
  labelled cells skipped), weighted by labelled cells per block; BCE + Dice loss with 255
  ignored; AdamW 1e-3 with cosine decay, batch 8, mixed precision; 2,000 chips per epoch,
  up to 40 epochs, stop after 8 without a better val IoU.
- Augmentation: flips, 90 degree turns, per-band gain/offset jitter (+-15%), and sensor
  changes (`[sensor_aug]`): Gaussian blur (30% of chips, sigma up to 1.2 cells) or unsharp
  sharpening (30%, amount up to 1.5), a pass through a coarser pixel (30%, up to 1.6x) and
  light noise (20%). The sensor changes make the crown boundary less dependent on image
  sharpness, which differs between NAIP flights.
- Model file: `data/ml/models/unet_2017_aug.pt` (`model_tag = "aug"`); the first model
  without sensor changes stays as `unet_2017.pt` (`model_tag = ""`).
- Validation: fixed 4 x 4 chip grid per val block, IoU at 0.5 picks the checkpoint.
- Prediction: 1,024 px windows read with a 64 px margin (cropped after); probability
  stored as percent (0-100).
- Threshold (`threshold_method = "share_landcover"`): the cut-off on val blocks where the
  model's canopy share equals the NYC 2017 land cover share. Picking by best IoU against
  the LiDAR labels (`"iou_labels"`, first model) favoured recall and drew crowns too wide
  (28.1% canopy); an unbiased total matters for any later comparison between years.
  NDVI (baseline) uses the same rule. Scores are then computed once on test blocks.

Results (RTX 3050 Laptop 4 GB, 40 epochs in 33.0 min; prediction 0.5 min per year):

```mermaid
xychart-beta
    title "Validation IoU per epoch (%)"
    x-axis "Epoch" 1 --> 40
    y-axis "IoU (%)" 55 --> 70
    line [59.2, 59.0, 60.8, 60.2, 62.5, 63.4, 63.5, 64.2, 63.7, 64.4, 65.1, 65.0, 65.0, 65.1, 65.6, 65.7, 65.9, 65.4, 65.5, 66.6, 66.6, 66.5, 67.0, 67.1, 67.9, 67.3, 67.6, 67.2, 67.8, 67.9, 68.0, 68.1, 67.8, 68.6, 68.4, 68.5, 68.4, 68.4, 68.5, 68.6]
```

```mermaid
xychart-beta
    title "Loss per epoch"
    x-axis "Epoch" 1 --> 40
    y-axis "BCE + Dice" 0.4 --> 0.75
    line [0.695, 0.641, 0.618, 0.603, 0.591, 0.576, 0.565, 0.559, 0.559, 0.552, 0.542, 0.542, 0.538, 0.537, 0.533, 0.534, 0.528, 0.525, 0.525, 0.52, 0.514, 0.51, 0.513, 0.505, 0.505, 0.503, 0.496, 0.5, 0.49, 0.486, 0.49, 0.484, 0.48, 0.477, 0.482, 0.481, 0.48, 0.477, 0.472, 0.476]
    line [0.627, 0.616, 0.6, 0.61, 0.57, 0.544, 0.557, 0.537, 0.552, 0.54, 0.527, 0.528, 0.526, 0.527, 0.514, 0.519, 0.511, 0.516, 0.523, 0.501, 0.497, 0.503, 0.494, 0.494, 0.48, 0.485, 0.484, 0.487, 0.479, 0.478, 0.477, 0.475, 0.479, 0.469, 0.471, 0.469, 0.471, 0.47, 0.469, 0.466]
```

Lines: train loss (first series) and validation loss (second). Validation loss stays at
or below train loss (train chips are augmented, so harder); the two fall together, so no
overfitting. Best checkpoint: epoch 34, val IoU 68.6% at 0.5 (first model: 68.5%, so the
sensor changes cost no accuracy on 2017).

Test blocks (20 blocks never used for training or choices); thresholds picked on val:
U-Net 0.70, NDVI 0.46.

| Model | Reference | IoU | Precision | Recall | F1 |
|---|---|---|---|---|---|
| U-Net | LiDAR labels | 68.0 | 78.5 | 83.5 | 80.9 |
| NDVI | LiDAR labels | 52.6 | 67.6 | 70.3 | 68.9 |
| U-Net | Land cover 2017 | **76.0** | 86.0 | 86.7 | 86.3 |
| NDVI | Land cover 2017 | 59.3 | 75.3 | 73.7 | 74.5 |
| LiDAR labels | Land cover 2017 | 74.8 | 87.8 | 83.5 | 85.6 |

```mermaid
xychart-beta
    title "Test IoU against the NYC 2017 land cover (%)"
    x-axis ["NDVI", "LiDAR labels", "U-Net (IoU threshold)", "U-Net (share threshold)"]
    y-axis "IoU (%)" 0 --> 100
    bar [59.3, 74.8, 75.3, 76.0]
```

- The U-Net beats the NDVI baseline by 17 points: NDVI cannot separate lawns, fields and
  cemeteries from trees.
- The U-Net scores slightly above its own LiDAR labels: the labels leave out building
  edges, bridges and leaf-off crowns, which the model maps from the image.
- With the share threshold, precision and recall are balanced (86.0 / 86.7; first
  model at 0.42: 80.8 / 91.7) and canopy in `canopy_2017.tif` is 24.9% (land cover 24.8%,
  CHM 21.1%).
- QGIS check (first model): lawns, meadows, sports fields and roads are left out; the only
  false canopy seen was thin streaks on open lawns (pole shadows); street trees are
  picked up.
- NAIP 2022 at the same threshold: 22.6% canopy; against the 2021 land cover (26.7%,
  TNC / UVM SAL) IoU 69.4, precision 89.1, recall 75.9. The 2022 map is reliable where it
  marks canopy but misses about a quarter of it (crisper 2022 crowns, two flight dates).
  Trade-off: the first model at 0.42 gave IoU 70.2 on 2022 (25.3% canopy); the stricter
  threshold that removes the 2017 bias makes 2022 more conservative. Change is measured
  per crown (below), which is robust to this.

### Canopy change

Question: where were trees lost between 2017 (LiDAR + NAIP) and 2022 (NAIP)?
Reference for checks only: 2021 NYC land cover and 2017-2021 canopy change (TNC / UVM SAL,
LiDAR in both years, 6 in, CC BY-NC-SA 4.0); not used in any output.

#### Pixel change (not used as a product)

`ml change` compares the two U-Net maps after the same clean-up (holes under 25 m2
filled, patches under 10 m2 dropped, changes under 50 m2 ignored), with a noise floor
from stable areas (canopy lost deep inside 2017 forest, gained deep inside open ground).
Four rounds, each checked with `ml ref` against the reference:

| Round | 2017 canopy | 2022 canopy | Net change | Loss precision | Gain recall |
|---|---|---|---|---|---|
| First model, IoU threshold | 28.1% | 25.4% | -3.1 km2 | 26.7% | 13.0% |
| + 2022 threshold matched on street trees | 28.1% | 26.5% | -2.0 km2 | 28.5% | 14.9% |
| + 2017 threshold matched to land cover | 25.0% | 23.5% | -2.0 km2 | 25.0% | 16.6% |
| Sensor-augmented model, one threshold | 25.0% | 22.7% | -2.5 km2 | 27.1% | 12.9% |
| Reference 2017-2021 | 24.8% | 26.7% (2021) | **+3.9 km2** | | |

```mermaid
xychart-beta
    title "Net canopy change 2017-2022 by round vs reference 2017-2021 (km2)"
    x-axis ["Round 1", "Round 2", "Round 3", "Round 4", "Reference"]
    y-axis "km2" -4 --> 4
    bar [-3.1, -2.0, -2.0, -2.5, 3.9]
```

The pixel maps show a loss where the reference shows a gain, in every round. Why:

- Crown edges move with the imagery. NAIP 2022 (0.6 m averaged to 1 m, July and
  September flights) gives crisper, tighter crowns than NAIP 2017 (1 m, Aug-Sep), so
  every crown edge can flip to "lost". Over millions of edge cells this adds up to
  2-4 points, more than the real change (about +2 points over 2017-2021).
- The shift is not uniform: street trees and forest interiors are off by different
  amounts, so a single threshold cannot correct both.
- Matching thresholds on trees present in both years also removes real crown growth,
  which is most of the reference gain.
- Sensor augmentation steadied forest interiors (stable-forest loss 2.2%, from 3.6-6.2%)
  but did not remove the edge shift.

#### Crown change (`ml crowns`)

Each LiDAR crown from `rooftree trees` (>= 10 m2; 239,597 crowns) is checked as a whole:
the share of its cells mapped as canopy in 2017 (`share0`) and in 2022 (`share1`).
Edge shrinkage lowers a crown's share a little; a removed tree takes it to about zero.

- not_seen: share0 < 0.5 (crown not clearly mapped in 2017; skipped)
- removed: >= 30 m2, >= 8 m tall, share0 >= 0.7 and share1 <= 0.02
- possible: share1 <= 0.15, not removed
- thinned: share1 < half of share0
- kept: the rest

The strict rule for "removed" was picked with `ml crowns-tune`: 400 rule sets scored by
F1 against the reference loss on val blocks, then scored once on test blocks
(val F1 52.2, test F1 52.0). All five best rule sets share height >= 8 m and share1 <= 0.02.

Results (whole borough, `results.crown_change`, view `results.crown_change_map`):

| Status | Crowns | Area | Precision vs reference | Recall vs reference | Precision by eye (n) |
|---|---|---|---|---|---|
| Removed | 7,876 | 0.65 km2 | 48.7% | 30.9% | **62.2% +- 14.2 (45)** |
| Possible | 17,904 | 0.84 km2 | 32.6% | 47.0% | 31.8% +- 13.8 (44) |
| Removed + possible | 25,780 | 1.49 km2 | 37.5% | **78.0%** | 47.2% +- 10.4 (89) |
| Thinned | 12,942 | 1.10 km2 | | | |
| Kept | 137,294 | | 0.9% lost in reference | | |
| Not seen in 2017 | 63,581 | | | | |

```mermaid
xychart-beta
    title "Share of reference-lost trees found (recall, %)"
    x-axis ["Pixel loss", "Removed", "Possible", "Removed + possible"]
    y-axis "Recall (%)" 0 --> 100
    bar [34.8, 30.9, 47.0, 78.0]
```

```mermaid
xychart-beta
    title "Precision of the removal flags (%): reference vs hand check"
    x-axis ["Pixel loss (ref)", "Removed (ref)", "Removed (eye)", "Possible (ref)", "Possible (eye)"]
    y-axis "Precision (%)" 0 --> 100
    bar [27.1, 48.7, 62.2, 32.6, 31.8]
```

- Recall of lost crowns rises from 35% (pixel loss) to 78% (removed + possible); a crown
  called kept is lost in the reference in only 0.9% of cases.
- Hand check (`ml crown-check`): 50 random crowns per level, shuffled, status column
  hidden, marked on NAIP 2017 vs 2022 (1 gone, 0 still there); 11 of 100 left unmarked
  (too blurry, or hidden by a leaning building).
- "Removed" scores higher by eye (62%) than against the reference (49%): the reference
  ends in 2021, so trees cut in 2021-2022 count as false there. "Possible" agrees in
  both checks (about 32%).
- Use: "removed" = likely removed since 2017 (about 6 in 10 confirmed by eye);
  "possible" = a screening list for field checks, not a finding.

Known limits:

- Trees under 8 m or under 30 m2 are never "removed", only "possible": half of the
  reference losses are such small or young trees.
- False removals: crowns that were not trees in the 2017 image (building edges, poles,
  or trees cut between the LiDAR flight in May-July and the NAIP flight in Aug-Sep 2017),
  and trees hidden in 2022 by relief displacement of tall buildings.
- New trees are not covered: a tree planted after 2017 has no LiDAR crown.

### Trees and solar conflict

`rooftree conflict` finds the trees that shade good solar roofs and puts each tract in one
of four classes. Rules come from published practice (see References):

- Conflict face: a usable face (see Solar) that loses >= 10% of its yearly sun to trees.
  Typical rooftop shading costs 7-8% of yearly sun [2], so 10% is above the usual level.
- Severe face: loses >= 20% to trees. NREL counts a roof as suitable only if it gets at
  least 80% of the output of an unshaded roof [1], so trees alone make it fail that test.
- Shading crown: treetop (DTM + crown height) above the mean roof elevation, within
  4.3 x that height difference of the face (longest shadow on 21 December), and at a
  bearing of 108-252 degrees from the face; outside that arc a tree cannot shade it [3].
  The search stops at 150 m, the horizon distance of the solar step.
- Each face's tree loss is split across its crowns by a rough sky share,
  (rise / distance) x (diameter / distance).
- Main shader: the crown with the largest share of a face's loss, plus any crown with a
  share of 25% or more (`shade_links.main`, `crown_role.main_shader`).
- Tree loss vs need: removed crowns (Canopy change) per km2 of 2017 canopy in high and
  low need tracts. Two-sided permutation test (need labels shuffled across tracts,
  10,000 draws) and a 95% bootstrap interval of the high / low ratio.
- Crown role (`results.crown_role`): `shades_solar`, else `removed` (by 2022, see Canopy
  change), else `street_tree` (holds a NYC Parks point), else `other`; the flags are also
  kept as separate columns.
- Tract class (`results.tract_conflict`): ranked tracts split at the median of the planting
  priority (tree need) and of usable solar output per km2 of land (MWh/km2/yr).

| | Solar output below median | Solar output at or above median |
|---|---|---|
| Tree need at or above median | Plant first | Coordinate |
| Tree need below median | Maintain | Solar first |

Bivariate maps usually split each axis in thirds (3 x 3 = 9 classes) [4, 5]. Medians are
used here because the four classes are action labels; thirds would leave about 38 tracts
per cell.

Tables and QGIS views: `results.conflict_faces` (+ `_map`), `results.shade_links`
(+ `_map`, lines from face to treetop), `results.crown_role` (+ `_map`),
`results.tract_conflict`.

Full run (0.5 min): 861 conflict faces (0.6% of usable faces), 125 severe; 354.5 MWh/yr
lost to trees on them, 0.02% of the 1,770 GWh/yr rooftop potential. 12,440 links (about 14
crowns per face; the reach rule is generous), 2 faces with no linked crown.

- Main shaders: 976 crowns for 861 faces; median 64% of a face's tree loss comes from its
  main shaders. 127 (13%) are street trees, so most conflicts involve private trees.
- Shading crowns removed by 2022: 184 of 7,732 (2.4%), main shaders 37 of 976 (3.8%),
  against 3.3% of all crowns: no sign that trees shading good roofs are cut more often.

| Class | Tracts | People | Conflict faces | Severe | Main shaders | MWh/yr lost | Removed crowns per km2 canopy |
|---|---|---|---|---|---|---|---|
| Coordinate | 135 | 601,844 | 66 | 8 | 80 | 16.9 | 530.0 |
| Plant first | 35 | 135,813 | 26 | 3 | 31 | 13.7 | 581.0 |
| Solar first | 35 | 155,567 | 36 | 2 | 43 | 10.5 | 485.5 |
| Maintain | 134 | 504,497 | 669 | 100 | 752 | 279.8 | 450.5 |
| Not ranked | 22 | 7,058 | 57 | 11 | 65 | 29.5 | 149.2 |

- Need and solar output go together: 269 tracts are Coordinate or Maintain, 70 are Plant
  first or Solar first (about 170 expected if the axes were unrelated). Dense, high-need
  tracts have the most flat roof per km2.
- 78% of conflict faces and 79% of the loss are in Maintain tracts: low-density house
  areas under large trees. In Coordinate tracts (half the population) tree planting and
  rooftop solar rarely collide today.
- Tree loss vs need: high-need tracts lost 545 removed crowns per km2 of canopy, low-need
  tracts 454 (ratio 1.20, bootstrap 95% CI 1.01-1.42, permutation p = 0.07, 170 vs 169
  tracts). A tendency, not clearly beyond chance.

QGIS check (2026-12-10): the three worst faces (54%, 48%, 42% loss) and one 13% face were
inspected on a satellite basemap. In all four the main link pointed south or south-east
(127-182 degrees) to a real tree 13-22 m above the roof and 6-8 m away, carrying 54-68% of
the loss; no unlinked tree was missed. The severe faces were roof fragments under closed
canopy on large wooded lots; the 13% face was a row house with a backyard tree.

Known limits: shade from crowns within 1.5 m of a footprint is not in the CHM (see Solar),
so conflicts there are missed. The link rule is geometric, not a per-hour ray trace, so a
linked crown may cast little of the loss. Crowns are 2017; removed and new trees since then
change the picture. The gap test treats tracts as independent; neighbouring tracts are alike,
so its p-value is optimistic.

### Web export

`rooftree export` writes the site's data to `data/web` (`--only` runs single steps):

| File | Content |
|---|---|
| `roofs.pmtiles` | layer `buildings` (zoom 13-14): kWh/yr, kWh per m2 of footprint, % lost to trees, worst conflict level; layer `faces` (zoom 15-16): face class (0 usable, 1 north-facing, 2 small, 3 steep), kWh/m2/yr, kWh/yr, % lost to trees, conflict level, building kWh/yr; layer `new`: footprints built after 2017 |
| `trees.pmtiles` | layer `crowns`: height, role (0 other, 1 street tree, 2 removed, 3 shades a good roof), main shader, removed; layer `links`: main shade links |
| `canopy.pmtiles` | canopy height classes (2-10, 10-20, 20-30, 30+ m) as PNG tiles, zoom 11-16 |
| `tracts.geojson` | class, people, canopy %, HVI, income, need rank, solar MWh/km2, conflicts, removed crowns |
| `bronx.geojson` | borough outline |
| `summary.json` | headline figures and map bounds |
| `showcase.copc.laz` | LiDAR points for a 500 m square in Fieldston, Riverdale (source CRS, noise removed) |
| `shade/shade_<MMDD_HHMM>.pmtiles`, `shade/shade.json` | 8 shade snapshots for the sun dial (step `shade`): 1 m cells, 0 sun / 1 building or terrain shade / 2 tree shade |

Faces and crowns cover zoom 15-16 (simplified 0.25 m), buildings zoom 13-14 (simplified
1 m); tiles are overzoomed beyond zoom 16. GDAL writes
them through its PMTiles driver. Canopy tiles: CHM warped to web mercator at zoom 16
(maximum height per cell), coloured with `gdaldem color-relief`, written as MBTiles with
overviews, then converted with the `pmtiles` package. The 2021 TNC layers are not exported
(CC BY-NC-SA).

First full run (2026-12-10, about 4 min, before the buildings layer): roofs 33.7 MB
(202,427 faces, 1,323 newer footprints), trees 37.2 MB (262,310 crowns, 1,054 main links),
canopy 14.5 MB, tracts 0.3 MB, showcase 40.0 MB (5.55 million points from 2 files, 37
conflict faces inside); about 0.13 GB in all. The full Bronx LiDAR (about 17 GB) stays on
NOAA's servers; the site links the showcase to the hosted COPC viewer Eptium (eptium.com;
viewer.copc.io now redirects there), which needs `https://eptium.com` in the R2 CORS origins.

Shade snapshots (`rooftree export --only shade`, 23 min, 122 MB): sun position for the
borough centre (pvlib, America/New_York) on 21 June at 08:00, 11:00, 14:00, 17:00 and
21 December at 09:00, 11:00, 13:00, 15:00. Each 1 m cell (DSM block maximum) marches
towards the sun up to 250 m over the DSM and over the DSM with canopy set to ground: shaded
on both = building or terrain shade, only on the first = tree shade (0.3 m tolerance).

### Web site

Static site in `web/` (no build step): MapLibre GL JS 4.7, PMTiles 3.2, data from R2
(`r2:eo-portfolio/rooftree`, public r2.dev URL in `web/config.js`).

| File | Content |
|---|---|
| `index.html` | layout, legend, sun dial, About and sources dialog |
| `app.js` | maps, layers, swipe, dial, search, cards, guided stops |
| `style.css` | dark theme (navy `#060b18`, amber sun, mint canopy, pink conflicts); bottom sheet under 760 px |
| `config.example.js` | template for `config.js` (gitignored): R2 base URL, basemap style, Esri key |
| `favicon.svg` | sun dial logo |

Features:

- Two view-synced maps with a swipe: left "Sun on roofs" (tracts, then buildings from
  zoom 13, roof faces from zoom 15, coloured by kWh), right "Tree canopy" (tract canopy,
  canopy height raster, crowns, faint building outlines). Drag the line or the handle.
- Sun dial: 21 June / 21 December, four times each, Play button; shade snapshots crossfade
  from zoom 13.
- Pink outline = trees vs solar conflict (pulsing): a crown that shades a good roof
  (circle in the legend) and the roof it shades (square). Grey dashed crown = likely
  removed since 2017. Checkbox to hide the canopy colour and see the trees underneath.
- Neighbourhoods tab: the 2x2 tract classes (Plant first, Coordinate, Maintain, Solar
  first) with an info tooltip; picking a class dims the others.
- Address search (NYC GeoSearch, Bronx only) with a pin; click cards for roof sections,
  buildings, crowns and tracts (kWh a year, share lost to trees, homes powered at the EIA
  2024 New York average of 571 kWh a month).
- Guided stops: Whole Bronx, Fieldston (link to the LiDAR showcase in Eptium), Hunts
  Point, Co-op City, Van Cortlandt Park.
- Basemap: OpenFreeMap dark (its buildings hidden, roads faded to 40%, hidden over
  satellite); Esri World Imagery toggle.
- About dialog: plain-language "How it was made" (including the U-Net canopy model) and
  all data sources.

![Fieldston at zoom 17, 21 June 2 pm: roof sun and shade on the left, crowns on the right, pink trees vs solar conflicts, roof card](docs/img/site-fieldston.png)

![Neighbourhoods tab: 2x2 tract classes with the group definitions](docs/img/site-neighbourhoods.png)

<p>
  <img src="docs/img/site-mobile.jpeg" alt="Phone layout: sun dial bar, map and bottom sheet" width="300">
  <img src="docs/img/site-3d.png" alt="Fieldston LiDAR showcase in Eptium" width="520">
</p>

Phone layout (bottom sheet) and the Fieldston LiDAR showcase (5.55 million points) in Eptium.

Local test:

```
python -m http.server 8000 -d web
```

Deploy:

1. Upload `data/web` to R2 (rclone lives in the `corona` env):
   `conda run --no-capture-output -n corona rclone copy data\web r2:eo-portfolio/rooftree --exclude "work/**" --header-upload "Cache-Control: public, max-age=86400" --progress`
2. R2 CORS origins: `http://localhost:8000`, `https://bronxroofstrees.pages.dev`,
   `https://eptium.com`; methods GET and HEAD; `range` allowed; ETag, Content-Length and
   Content-Range exposed.
3. Esri API key credential for this site only (Basemaps privilege), referrers
   `https://bronxroofstrees.pages.dev`, `https://*.bronxroofstrees.pages.dev`,
   `http://localhost:8000`, `http://127.0.0.1:8000`. Saving new referrers invalidates the
   key, so each site keeps its own credential.
4. Cloudflare Pages project `bronxroofstrees`, direct upload of the `web` folder
   (including `config.js`); later updates via Create deployment.

Known limits: the dial shows 8 fixed moments, not a continuous day; shade uses one sun
position for the whole borough; heights and crowns are 2017; the 3D view covers one 500 m
square.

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

## References

Standards and studies behind the rules:

1. Gagnon, P., Margolis, R., Melius, J., Phillips, C., Elmore, R. (2016). *Rooftop Solar Photovoltaic Technical Potential in the United States: A Detailed Assessment.* NREL/TP-6A20-65298. https://www.nrel.gov/docs/fy16osti/65298.pdf
2. Levinson, R., Akbari, H., Pomerantz, M., Gupta, S. (2009). Solar access of residential rooftops in four California cities. *Solar Energy* 83(12), 2120-2135. https://eta-publications.lbl.gov/publications/solar-access-residential-rooftops
3. NYC Mayor's Office of Environmental Coordination. *CEQR Technical Manual, Chapter 8: Shadows.* https://www.nyc.gov/assets/oec/technical-manual/08_Shadows_2025.pdf
4. CDC Diabetes Surveillance System. *Bivariate choropleth maps: FAQ.* https://usdss.cdc.gov/diabetes/data/tutorials/analysis/faq_bvc.html
5. Axis Maps. *Cartography Guide: Bivariate choropleth.* https://www.axismaps.com/guide/bivariate-choropleth

Methods and software:

6. Liu, B.Y.H., Jordan, R.C. (1963). The long-term average performance of flat-plate solar-energy collectors. *Solar Energy* 7(2), 53-74 (isotropic sky model).
7. Holmgren, W.F., Hansen, C.W., Mikofski, M.A. (2018). pvlib python: a python package for modeling solar energy systems. *Journal of Open Source Software* 3(29), 884.
8. Fischler, M.A., Bolles, R.C. (1981). Random sample consensus. *Communications of the ACM* 24(6), 381-395 (RANSAC roof planes).
9. Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: convolutional networks for biomedical image segmentation. *MICCAI 2015* (canopy model).
10. He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016* (ResNet-34 encoder).

Data sources are listed under Data vintages.

## Layout

```
config/     settings.toml
sql/        database setup and views
src/        rooftree package and CLI
tests/      pytest (offline by default; -m db for database tests)
data/       raw, work and out (not in git)
```
