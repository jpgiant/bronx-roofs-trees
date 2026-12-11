"""Pipeline settings."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
SQL_DIR = ROOT / "sql"


class Db(BaseModel):
    host: str = "localhost"
    port: int = 5432
    user: str = "postgres"
    database: str = "rooftree"


class Area(BaseModel):
    name: str
    crs: int
    boro_code: int
    county_fips: str
    buffer_m: float = 200


class Grid(BaseModel):
    resolution_m: float
    tile_buffer_m: float = 20
    canopy_min_m: float = 2.0
    tile_size_m: float = 500
    multi_return_min: float = 0.2
    outlier_mean_k: int = 0
    outlier_multiplier: float = 3.0
    despike_m: float = 3.0
    footprint_buffer_m: float = 1.5
    roughness_min_m: float = 0.4
    min_patch_m2: float = 10.0
    tree_rescue_m: float = 2.0
    structure_buffer_m: float = 2.0
    thin_window_m: float = 2.5
    thin_max_m: float = 5.0
    max_tree_m: float = 45.0
    dtm_fill_m: float = 150
    dsm_fill_m: float = 2
    block_px: int = 2048
    workers: int = 3

    @field_validator("resolution_m")
    @classmethod
    def _resolution(cls, v):
        if not 0.1 <= v <= 5:
            raise ValueError(f"resolution_m out of range 0.1-5: {v}")
        return v

    @field_validator("tile_size_m")
    @classmethod
    def _tile_size(cls, v):
        if v <= 0:
            raise ValueError(f"tile_size_m must be > 0: {v}")
        return v

    @field_validator(
        "tile_buffer_m",
        "canopy_min_m",
        "dtm_fill_m",
        "dsm_fill_m",
        "footprint_buffer_m",
        "roughness_min_m",
        "min_patch_m2",
        "tree_rescue_m",
        "structure_buffer_m",
        "thin_window_m",
        "thin_max_m",
        "max_tree_m",
    )
    @classmethod
    def _non_negative(cls, v):
        if v < 0:
            raise ValueError(f"must be >= 0: {v}")
        return v


class Roofs(BaseModel):
    id_column: str = "bin"
    year_column: str = "construction_year"
    survey_year: int = 2017
    inset_m: float = 0.5
    min_height_m: float = 2.0
    max_multi_share: float = 0.5
    min_face_m2: float = 5.0
    ransac_dist_m: float = 0.15
    ransac_iter: int = 1000
    max_faces: int = 20
    merge_rmse_m: float = 0.08
    min_width_m: float = 1.5
    flat_deg: float = 5.0
    tile_size_m: float = 500
    workers: int = 3

    @field_validator("inset_m", "min_height_m", "min_face_m2", "flat_deg")
    @classmethod
    def _non_negative(cls, v):
        if v < 0:
            raise ValueError(f"must be >= 0: {v}")
        return v

    @field_validator("ransac_dist_m", "tile_size_m")
    @classmethod
    def _positive(cls, v):
        if v <= 0:
            raise ValueError(f"must be > 0: {v}")
        return v


class Solar(BaseModel):
    sample_m: float = 2.0
    max_dist_m: float = 150.0
    directions: int = 36
    horizon_cell_m: float = 1.0
    point_offset_m: float = 0.3
    albedo: float = 0.2
    leaf_on_months: list[int] = [5, 6, 7, 8, 9, 10]
    tree_block_leaf_on: float = 1.0
    tree_block_leaf_off: float = 0.5
    max_slope_deg: float = 45.0
    min_area_m2: float = 10.0
    max_off_south_deg: float = 90.0
    fill_flat: float = 0.7
    fill_sloped: float = 0.85
    efficiency: float = 0.20
    system_loss: float = 0.14
    tile_size_m: float = 500
    workers: int = 3

    @field_validator("sample_m", "max_dist_m", "horizon_cell_m", "tile_size_m")
    @classmethod
    def _positive(cls, v):
        if v <= 0:
            raise ValueError(f"must be > 0: {v}")
        return v

    @field_validator(
        "albedo",
        "tree_block_leaf_on",
        "tree_block_leaf_off",
        "fill_flat",
        "fill_sloped",
        "efficiency",
        "system_loss",
    )
    @classmethod
    def _share(cls, v):
        if not 0 <= v <= 1:
            raise ValueError(f"must be between 0 and 1: {v}")
        return v

    @field_validator("directions")
    @classmethod
    def _directions(cls, v):
        if v < 4:
            raise ValueError(f"directions must be >= 4: {v}")
        return v


class Trees(BaseModel):
    min_height_m: float = 3.0
    smooth_sigma_m: float = 0.75
    window_base_m: float = 2.0
    window_per_m: float = 0.16
    window_min_m: float = 2.0
    window_max_m: float = 6.0
    match_m: float = 3.0
    survey_date: str = "2017-05-01"
    min_population: int = 100
    weight_hvi: float = 1.0
    weight_canopy: float = 1.0
    weight_income: float = 1.0
    tile_size_m: float = 500
    margin_m: float = 20
    workers: int = 3

    @field_validator(
        "min_height_m", "smooth_sigma_m", "window_min_m", "match_m", "tile_size_m", "margin_m"
    )
    @classmethod
    def _positive(cls, v):
        if v <= 0:
            raise ValueError(f"must be > 0: {v}")
        return v

    @field_validator("weight_hvi", "weight_canopy", "weight_income", "window_per_m")
    @classmethod
    def _non_negative(cls, v):
        if v < 0:
            raise ValueError(f"must be >= 0: {v}")
        return v


class Ml(BaseModel):
    train_year: int = 2017
    apply_year: int = 2022
    naip_state: str = "ny"
    label_min_share: float = 0.5
    valid_min_share: float = 0.5
    edge_ignore_m: float = 1.5
    structure_ignore_m: float = 2.0
    block_m: float = 1000
    min_land_share: float = 0.1
    splits: list[float] = [0.7, 0.15, 0.15]
    strata: int = 5
    seed: int = 42
    canopy_class: int = 1
    workers: int = 4

    @field_validator("label_min_share", "valid_min_share", "min_land_share")
    @classmethod
    def _share(cls, v):
        if not 0 <= v <= 1:
            raise ValueError(f"must be between 0 and 1: {v}")
        return v

    @field_validator("block_m")
    @classmethod
    def _positive(cls, v):
        if v <= 0:
            raise ValueError(f"must be > 0: {v}")
        return v

    @field_validator("splits")
    @classmethod
    def _splits(cls, v):
        if len(v) != 3 or abs(sum(v) - 1) > 1e-6 or min(v) < 0:
            raise ValueError(f"splits must be three shares summing to 1: {v}")
        return v


class Unet(BaseModel):
    encoder: str = "resnet34"
    encoder_weights: str = "imagenet"
    chip_px: int = 256
    chip_min_labelled: float = 0.2
    eval_chips_per_side: int = 4
    batch: int = 8
    epochs: int = 40
    chips_per_epoch: int = 2000
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    jitter: float = 0.15
    predict_block_px: int = 1024
    predict_margin_px: int = 64
    threshold_method: Literal["share_landcover", "iou_labels"] = "share_landcover"
    model_tag: str = "aug"
    seed: int = 42

    @field_validator("chip_px", "predict_block_px", "predict_margin_px")
    @classmethod
    def _multiple_of_32(cls, v):
        if v <= 0 or v % 32:
            raise ValueError(f"must be a positive multiple of 32: {v}")
        return v

    @field_validator("chip_min_labelled", "jitter")
    @classmethod
    def _unit(cls, v):
        if not 0 <= v <= 1:
            raise ValueError(f"must be between 0 and 1: {v}")
        return v


class SensorAug(BaseModel):
    enabled: bool = True
    blur_p: float = 0.3
    blur_sigma_max: float = 1.2
    sharpen_p: float = 0.3
    sharpen_max: float = 1.5
    resample_p: float = 0.3
    resample_max: float = 1.6
    noise_p: float = 0.2
    noise_sd: float = 0.05

    @field_validator("blur_p", "sharpen_p", "resample_p", "noise_p")
    @classmethod
    def _prob(cls, v):
        if not 0 <= v <= 1:
            raise ValueError(f"must be between 0 and 1: {v}")
        return v

    @field_validator("resample_max")
    @classmethod
    def _coarser(cls, v):
        if v <= 1.1:
            raise ValueError(f"must be above 1.1: {v}")
        return v


class Change(BaseModel):
    hole_fill_m2: float = 25
    min_patch_m2: float = 10
    min_change_m2: float = 50
    interior_m: float = 30
    share_cell_px: int = 10
    min_change_pts: float = 2.0
    points_per_class: int = 50
    seed: int = 42
    ref_canopy_class: int = 1
    ref_gain_code: int = 2
    ref_loss_code: int = 3
    calib_radius_m: float = 6.0
    calib_growth_pct: float = 0.0
    crown_min_area_m2: float = 10.0
    crown_seen_min: float = 0.5
    crown_removed_max: float = 0.15
    crown_thinned_ratio: float = 0.5
    crown_min_height_m: float = 0.0
    crown_check_n: int = 50
    crown_strict_min_area_m2: float = 30.0
    crown_strict_min_height_m: float = 8.0
    crown_strict_seen_min: float = 0.7
    crown_strict_removed_max: float = 0.02
    tune_min_area_m2: list[float] = [10, 15, 20, 30, 50]
    tune_min_height_m: list[float] = [0, 4, 6, 8]
    tune_seen_min: list[float] = [0.5, 0.6, 0.7, 0.8]
    tune_removed_max: list[float] = [0.02, 0.05, 0.1, 0.15, 0.2]

    @field_validator("hole_fill_m2", "min_patch_m2", "min_change_m2", "interior_m", "calib_radius_m")
    @classmethod
    def _not_negative(cls, v):
        if v < 0:
            raise ValueError(f"must be >= 0: {v}")
        return v


class Conflict(BaseModel):
    conflict_loss_pct: float = 10.0
    severe_loss_pct: float = 20.0
    shadow_factor: float = 4.3
    arc_from_deg: float = 108.0
    arc_to_deg: float = 252.0
    removed_status: list[str] = ["removed"]
    main_min_share: float = 0.25
    test_n: int = 10000
    seed: int = 42

    @field_validator("main_min_share")
    @classmethod
    def _share(cls, v):
        if not 0 < v <= 1:
            raise ValueError(f"must be in (0, 1]: {v}")
        return v

    @field_validator("conflict_loss_pct", "severe_loss_pct", "shadow_factor", "test_n")
    @classmethod
    def _positive(cls, v):
        if v <= 0:
            raise ValueError(f"must be > 0: {v}")
        return v

    @model_validator(mode="after")
    def _order(self):
        if self.severe_loss_pct < self.conflict_loss_pct:
            raise ValueError("severe_loss_pct must be >= conflict_loss_pct")
        if not 0 <= self.arc_from_deg < self.arc_to_deg <= 360:
            raise ValueError("need 0 <= arc_from_deg < arc_to_deg <= 360")
        return self


class Web(BaseModel):
    simplify_m: float = 0.25
    tract_simplify_m: float = 2.0
    vector_minzoom: int = 15
    vector_maxzoom: int = 16
    building_minzoom: int = 13
    building_simplify_m: float = 1.0
    canopy_minzoom: int = 11
    canopy_maxzoom: int = 16
    canopy_breaks_m: list[float] = [2, 10, 20, 30]
    canopy_colors: list[str] = ["#b7e4a7", "#74c476", "#31a354", "#006d2c"]
    keep_work: bool = False
    showcase_lon: float = -73.9020
    showcase_lat: float = 40.8930
    showcase_size_m: float = 500
    shade_times: list[str] = [
        "2026-06-21 08:00",
        "2026-06-21 11:00",
        "2026-06-21 14:00",
        "2026-06-21 17:00",
        "2026-12-21 09:00",
        "2026-12-21 11:00",
        "2026-12-21 13:00",
        "2026-12-21 15:00",
    ]
    shade_tz: str = "America/New_York"
    shade_cell_m: float = 1.0
    shade_block_m: float = 1000
    shade_max_dist_m: float = 250
    shade_relief_m: float = 60
    shade_tol_m: float = 0.3
    shade_workers: int = 3
    shade_minzoom: int = 13
    shade_maxzoom: int = 16
    shade_colors: list[str] = ["#1B2547", "#0B3B2E"]
    shade_alpha: list[int] = [150, 190]

    @model_validator(mode="after")
    def _check(self):
        if not 0 <= self.shade_minzoom <= self.shade_maxzoom <= 22:
            raise ValueError("need 0 <= shade_minzoom <= shade_maxzoom <= 22")
        if len(self.shade_colors) != 2 or len(self.shade_alpha) != 2:
            raise ValueError("shade_colors and shade_alpha need two entries (building, tree)")
        if min(self.shade_cell_m, self.shade_block_m, self.shade_max_dist_m) <= 0:
            raise ValueError("shade_cell_m, shade_block_m and shade_max_dist_m must be > 0")
        if not 0 <= self.vector_minzoom <= self.vector_maxzoom <= 22:
            raise ValueError("need 0 <= vector_minzoom <= vector_maxzoom <= 22")
        if not 0 <= self.building_minzoom < self.vector_minzoom:
            raise ValueError("need 0 <= building_minzoom < vector_minzoom")
        if not 0 <= self.canopy_minzoom <= self.canopy_maxzoom <= 22:
            raise ValueError("need 0 <= canopy_minzoom <= canopy_maxzoom <= 22")
        if len(self.canopy_breaks_m) != len(self.canopy_colors):
            raise ValueError("canopy_breaks_m and canopy_colors need the same length")
        if self.canopy_breaks_m != sorted(self.canopy_breaks_m):
            raise ValueError("canopy_breaks_m must increase")
        if self.showcase_size_m <= 0:
            raise ValueError("showcase_size_m must be > 0")
        return self


class Paths(BaseModel):
    data_dir: str = "data"

    @property
    def data(self) -> Path:
        p = Path(self.data_dir)
        return p if p.is_absolute() else ROOT / p

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def laz(self) -> Path:
        return self.data / "raw" / "laz"


class Sources(BaseModel):
    user_agent: str = "rooftree/0.1"
    boroughs: str
    lidar_index: str
    buildings: str
    structures: str
    trees: str
    hvi: str
    tracts: str
    zcta: str
    acs_api: str
    acs_year: int
    acs_vars: list[str]
    stac_api: str
    landcover: str = "https://data.cityofnewyork.us/download/he6d-2qns/application/zip"
    landcover_2021: str = (
        "https://zenodo.org/records/14053441/files/landcover_nyc_2021_6in.tif?download=1"
    )
    canopy_change_2021: str = (
        "https://zenodo.org/records/14053441/files/"
        "treecanopychange_nyc_2017_2021_6in.tif?download=1"
    )


class Lidar(BaseModel):
    survey: str
    min_free_gb: float = 20
    workers: int = 8


class R2(BaseModel):
    bucket: str
    prefix: str
    public_url: str


class Site(BaseModel):
    url: str


class Settings(BaseModel):
    db: Db
    area: Area
    grid: Grid
    roofs: Roofs = Roofs()
    solar: Solar = Solar()
    trees: Trees = Trees()
    ml: Ml = Ml()
    unet: Unet = Unet()
    sensor_aug: SensorAug = SensorAug()
    change: Change = Change()
    conflict: Conflict = Conflict()
    web: Web = Web()
    paths: Paths = Paths()
    sources: Sources
    lidar: Lidar
    r2: R2
    site: Site


def load_settings(path: Path | None = None) -> Settings:
    with open(path or CONFIG_DIR / "settings.toml", "rb") as f:
        return Settings.model_validate(tomllib.load(f))


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into os.environ without overwriting set values."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)
