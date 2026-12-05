"""Pipeline settings."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, field_validator

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
SQL_DIR = ROOT / "sql"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WORK_DIR = DATA_DIR / "work"
OUT_DIR = DATA_DIR / "out"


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

    @field_validator("resolution_m")
    @classmethod
    def _resolution(cls, v):
        if not 0.1 <= v <= 5:
            raise ValueError(f"resolution_m out of range 0.1-5: {v}")
        return v

    @field_validator("tile_buffer_m", "canopy_min_m")
    @classmethod
    def _non_negative(cls, v):
        if v < 0:
            raise ValueError(f"must be >= 0: {v}")
        return v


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
