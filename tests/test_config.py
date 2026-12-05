import os

import pytest
from pydantic import ValidationError

from rooftree.config import Grid, load_dotenv, load_settings


def test_settings_load():
    s = load_settings()
    assert s.area.crs == 6538
    assert s.area.boro_code == 2
    assert s.grid.resolution_m == 0.5
    assert s.db.database == "rooftree"
    assert s.r2.prefix == "rooftree"


@pytest.mark.parametrize(
    "field,value", [("resolution_m", 0.0), ("resolution_m", 10), ("tile_buffer_m", -1)]
)
def test_grid_bounds(field, value):
    kw = {"resolution_m": 0.5, field: value}
    with pytest.raises(ValidationError):
        Grid(**kw)


def test_dotenv_does_not_overwrite(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# note\nRT_A=from_file\nRT_B='quoted'\nRT_EMPTY=\n", encoding="utf-8")
    monkeypatch.setenv("RT_A", "already_set")
    monkeypatch.delenv("RT_B", raising=False)
    monkeypatch.delenv("RT_EMPTY", raising=False)
    load_dotenv(env)
    assert os.environ["RT_A"] == "already_set"
    assert os.environ["RT_B"] == "quoted"
    assert "RT_EMPTY" not in os.environ
