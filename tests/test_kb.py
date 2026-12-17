"""Base de connaissances : schéma, import YAML, enregistrement de runs (J3)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from training_diag.kb.schema import connect

REPO = Path(__file__).parents[1]
RULES_DIR = REPO / "rules"


def make_meta(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run-x"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "run_id": "run-x",
                "started_at": "2025-01-01T00:00:00+00:00",
                "status": "done",
                "model": {"depth": 6},
                "dataset": "synthetic",
                "themes": ["avion", "oiseau"],
                "hyperparams": {"lr": 0.001},
            }
        )
    )
    return run_dir


def test_connect_creates_all_tables(tmp_path):
    conn = connect(tmp_path / "kb.sqlite")
    names = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    assert {
        "runs",
        "themes",
        "rules",
        "signals",
        "remedies",
        "possible_outcomes",
        "applications",
        "verifications",
        "evidence",
        "folding_versions",
    } <= names


def test_import_rules_full_catalogue(tmp_path):
    from training_diag.kb.importer import import_rules

    conn = connect(tmp_path / "kb.sqlite")
    ids = import_rules(conn, RULES_DIR)
    assert len(ids) == 10
    assert conn.execute("SELECT COUNT(*) FROM rules").fetchone()[0] == 10
    assert conn.execute("SELECT COUNT(*) FROM remedies").fetchone()[0] == 30
    assert conn.execute("SELECT COUNT(*) FROM possible_outcomes").fetchone()[0] == 90
    assert all(len(r) == 64 for (r,) in conn.execute("SELECT yaml_hash FROM rules"))


def test_import_rules_updates_on_change(tmp_path):
    from training_diag.kb.importer import import_rules

    conn = connect(tmp_path / "kb.sqlite")
    import_rules(conn, RULES_DIR)
    custom = tmp_path / "rules-custom"
    custom.mkdir()
    rule = yaml.safe_load((RULES_DIR / "r-001.yaml").read_text())
    rule["confiance_initiale"] = 0.9
    (custom / "r-001.yaml").write_text(yaml.safe_dump(rule, allow_unicode=True))
    import_rules(conn, custom)
    row = conn.execute(
        "SELECT confidence, n_verified FROM rules WHERE rule_id = 'R-001'"
    ).fetchone()
    assert row[0] == 0.9
    assert conn.execute("SELECT COUNT(*) FROM rules").fetchone()[0] == 10


def test_register_run_and_themes(tmp_path):
    from training_diag.kb.importer import register_run

    conn = connect(tmp_path / "kb.sqlite")
    run_id = register_run(conn, make_meta(tmp_path))
    assert run_id == "run-x"
    themes = [r[0] for r in conn.execute("SELECT name FROM themes ORDER BY name")]
    assert themes == ["avion", "oiseau"]
    assert conn.execute("SELECT status FROM runs WHERE run_id = 'run-x'").fetchone()[0] == "done"


def test_cli_import_and_rules(tmp_path, capsys):
    from training_diag.kb.__main__ import main

    db = tmp_path / "kb.sqlite"
    main(["--db", str(db), "import-rules", "--rules", str(RULES_DIR)])
    out = json.loads(capsys.readouterr().out)
    assert len(out["imported"]) == 10
    main(["--db", str(db), "rules"])
    rules = json.loads(capsys.readouterr().out)
    assert {r["rule_id"] for r in rules} == {f"R-{i:03d}" for i in range(1, 11)}
