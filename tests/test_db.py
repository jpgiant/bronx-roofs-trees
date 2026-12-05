import pytest

from rooftree import db
from rooftree.config import SQL_DIR, Db, load_dotenv, load_settings


def test_conninfo_env_override(monkeypatch):
    monkeypatch.setenv("PGPORT", "6543")
    monkeypatch.setenv("PGPASSWORD", "pw")
    monkeypatch.delenv("PGHOST", raising=False)
    info = db.conninfo(Db())
    assert info["port"] == 6543
    assert info["host"] == "localhost"
    assert info["password"] == "pw"
    assert db.conninfo(Db(), database="postgres")["dbname"] == "postgres"


def test_sqlalchemy_url_encodes_password(monkeypatch):
    for k in ("PGHOST", "PGPORT", "PGUSER", "PGDATABASE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PGPASSWORD", "p@ss/word")
    url = db.sqlalchemy_url(Db())
    assert url == "postgresql+psycopg://postgres:p%40ss%2Fword@localhost:5432/rooftree"


def test_init_sql_creates_schemas():
    text = (SQL_DIR / "00_init.sql").read_text(encoding="utf-8")
    for name in db.SCHEMAS:
        assert f"CREATE SCHEMA IF NOT EXISTS {name};" in text
    assert "CREATE EXTENSION IF NOT EXISTS postgis;" in text


def test_setup_scripts_idempotent():
    for path in sorted(SQL_DIR.glob("0[0-9]_*.sql")):
        body = path.read_text(encoding="utf-8")
        assert "CREATE TABLE " not in body.replace("CREATE TABLE IF NOT EXISTS", ""), path.name


@pytest.mark.db
def test_init_live():
    load_dotenv()
    info = db.init(load_settings().db)
    assert info["schemas"] == sorted(db.SCHEMAS)
    assert info["srid_6538"]
