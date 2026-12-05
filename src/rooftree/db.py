"""PostgreSQL connection and setup."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

import psycopg
from psycopg import sql

from rooftree.config import SQL_DIR, Db

SCHEMAS = ("raw", "geom", "ml", "results")


def conninfo(db: Db, database: str | None = None) -> dict:
    """Connection keywords; PG* environment variables override settings."""
    info = {
        "host": os.environ.get("PGHOST", db.host),
        "port": int(os.environ.get("PGPORT", db.port)),
        "user": os.environ.get("PGUSER", db.user),
        "dbname": database or os.environ.get("PGDATABASE", db.database),
        "connect_timeout": int(os.environ.get("PGCONNECT_TIMEOUT", 10)),
    }
    if os.environ.get("PGPASSWORD"):
        info["password"] = os.environ["PGPASSWORD"]
    return info


def sqlalchemy_url(db: Db) -> str:
    """URL for geopandas/SQLAlchemy (psycopg 3 driver); credentials are percent-encoded."""
    i = conninfo(db)
    user = quote(i["user"], safe="")
    pw = f":{quote(i['password'], safe='')}" if "password" in i else ""
    return f"postgresql+psycopg://{user}{pw}@{i['host']}:{i['port']}/{i['dbname']}"


def engine(db: Db):
    """SQLAlchemy engine for pandas/geopandas writes."""
    from sqlalchemy import create_engine

    return create_engine(sqlalchemy_url(db))


def connect(db: Db, database: str | None = None, autocommit: bool = False) -> psycopg.Connection:
    return psycopg.connect(**conninfo(db, database), autocommit=autocommit)


def create_database(db: Db) -> bool:
    """Create the project database if missing. Returns True when created."""
    name = conninfo(db)["dbname"]
    with connect(db, database="postgres", autocommit=True) as con:
        exists = con.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        if exists:
            return False
        con.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        return True


def run_sql_file(con: psycopg.Connection, path: Path) -> None:
    con.execute(path.read_text(encoding="utf-8"))


def init(db: Db) -> dict:
    """Create database, extension and schemas; return server and extension versions."""
    created = create_database(db)
    with connect(db) as con:
        # setup scripts 00-09 in order
        for path in sorted(SQL_DIR.glob("0[0-9]_*.sql")):
            run_sql_file(con, path)
        con.commit()
        info = versions(con)
    info["created"] = created
    return info


def versions(con: psycopg.Connection) -> dict:
    row = con.execute(
        "SELECT current_setting('server_version'), postgis_lib_version(), "
        "postgis_proj_version()"
    ).fetchone()
    schemas = [
        r[0]
        for r in con.execute(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name = ANY(%s) ORDER BY 1",
            (list(SCHEMAS),),
        )
    ]
    # working CRS must be known to PostGIS
    srid = con.execute("SELECT count(*) FROM spatial_ref_sys WHERE srid = 6538").fetchone()[0]
    return {
        "postgres": row[0],
        "postgis": row[1],
        "proj": row[2].split()[0],  # version only, without PROJ settings
        "schemas": schemas,
        "srid_6538": bool(srid),
    }
