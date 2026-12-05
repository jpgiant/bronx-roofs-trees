"""Command line entry point."""

from __future__ import annotations

import argparse
import sys

import psycopg

from rooftree import db
from rooftree.config import load_dotenv, load_settings


def _conn_error(e: Exception) -> int:
    print(f"cannot connect to PostgreSQL: {e}".strip(), file=sys.stderr)
    print("check the server is running and PGPASSWORD is set in .env", file=sys.stderr)
    return 1


def _print_versions(info: dict) -> None:
    print(f"PostgreSQL {info['postgres']}, PostGIS {info['postgis']}, PROJ {info['proj']}")
    print(f"schemas: {', '.join(info['schemas']) or 'none'}")
    print(f"EPSG:6538 in spatial_ref_sys: {'yes' if info['srid_6538'] else 'NO'}")


def cmd_db_init(args, settings) -> int:
    try:
        info = db.init(settings.db)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except psycopg.errors.InsufficientPrivilege as e:
        print(f"permission denied: {e}".strip(), file=sys.stderr)
        print("user lacks CREATEDB; create the database as postgres", file=sys.stderr)
        return 1
    state = "created" if info["created"] else "already existed"
    print(f"database {db.conninfo(settings.db)['dbname']} {state}")
    _print_versions(info)
    return 0


def cmd_db_info(args, settings) -> int:
    try:
        with db.connect(settings.db) as con:
            info = db.versions(con)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except psycopg.errors.UndefinedFunction:
        print("PostGIS missing; run `rooftree db init`", file=sys.stderr)
        return 1
    _print_versions(info)
    return 0


def cmd_config(args, settings) -> int:
    print(settings.model_dump_json(indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rooftree", description="Bronx rooftop solar and trees")
    sub = p.add_subparsers(dest="command", required=True)

    p_db = sub.add_parser("db", help="database setup")
    db_sub = p_db.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser("init", help="create database, PostGIS and schemas").set_defaults(
        func=cmd_db_init
    )
    db_sub.add_parser("info", help="show server and extension versions").set_defaults(
        func=cmd_db_info
    )

    sub.add_parser("config", help="print resolved settings").set_defaults(func=cmd_config)
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()  # credentials from .env
    args = build_parser().parse_args(argv)
    settings = load_settings()
    return args.func(args, settings)


if __name__ == "__main__":
    sys.exit(main())
