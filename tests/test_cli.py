import json

import pytest

from rooftree import cli


def test_config_prints_json(capsys):
    assert cli.main(["config"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["area"]["crs"] == 6538


def test_command_required():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_ingest_steps_match():
    from rooftree import ingest

    assert cli.INGEST_STEPS == ingest.STEPS == list(ingest.STEP_FUNCS)


def test_ingest_rejects_unknown_step():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["ingest", "--only", "nope"])


def test_db_init_reports_connection_error(monkeypatch, capsys):
    import psycopg

    def fail(_db):
        raise psycopg.OperationalError("no server")

    monkeypatch.setattr(cli.db, "init", fail)
    assert cli.main(["db", "init"]) == 1
    assert "cannot connect" in capsys.readouterr().err
