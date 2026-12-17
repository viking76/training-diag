"""CLI unifiée : dispatch run / kb / dashboard / folding."""

from __future__ import annotations

import json
from pathlib import Path

from training_diag.__main__ import count_leaves, main, streamlit_command
from training_diag.folding import build_tree
from training_diag.kb.importer import load_rules
from training_diag.kb.schema import connect

REPO = Path(__file__).parents[1]
RULES_DIR = REPO / "rules"


def test_streamlit_command_shape():
    cmd = streamlit_command("runs/x", "rules")
    assert cmd[1:3] == ["-m", "streamlit"]
    assert cmd[-2:] == ["--rules", "rules"]
    assert cmd[-3] == "--"
    assert cmd[4].endswith("app.py")


def test_kb_passthrough(tmp_path, capsys):
    main(["kb", "--db", str(tmp_path / "kb.sqlite"), "import-rules", "--rules", str(RULES_DIR)])
    out = json.loads(capsys.readouterr().out)
    assert len(out["imported"]) == 10


def test_folding_command(tmp_path, capsys):
    db = tmp_path / "kb.sqlite"
    main(["kb", "--db", str(db), "import-rules", "--rules", str(RULES_DIR)])
    out = tmp_path / "folding.json"
    main(["folding", "--rules", str(RULES_DIR), "--out", str(out), "--db", str(db)])
    assert out.exists()
    assert "feuilles" in capsys.readouterr().out
    count = connect(db).execute("SELECT COUNT(*) FROM folding_versions").fetchone()[0]
    assert count == 1
    tree = build_tree(load_rules(RULES_DIR))
    assert count_leaves(tree) >= 2


def test_run_command_end_to_end(tmp_path, capsys):
    import copy

    import yaml

    from tests.test_runner import TINY_CFG

    cfg = {**copy.deepcopy(TINY_CFG), "probe": {"enabled": False}}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    main(["run", "--config", str(cfg_path), "--out-dir", str(tmp_path / "runs")])
    summary = json.loads(capsys.readouterr().out)
    assert (tmp_path / "runs" / summary["run_id"] / "meta.json").exists()
