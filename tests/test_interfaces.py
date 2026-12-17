"""Interfaces dashboard : boucle remèdes D4/D5 et navigation folding (J5, J6, J7)."""

from __future__ import annotations

from pathlib import Path

import yaml

from tests.synth import make_run_with_loss
from training_diag.dashboard.views import (
    causes_path,
    declare_remedy,
    find_remedy_id,
    path_dot,
    remaining_rules,
    verify_remedy,
)
from training_diag.folding import build_tree
from training_diag.kb.importer import import_rules, load_rules
from training_diag.kb.schema import connect

REPO = Path(__file__).parents[1]
RULES_DIR = REPO / "rules"


def setup_kb_and_run(tmp_path: Path, losses: list[float]) -> tuple[Path, Path, Path]:
    db = tmp_path / "kb.sqlite"
    conn = connect(db)
    import_rules(conn, RULES_DIR)
    conn.close()
    run_dir = make_run_with_loss(tmp_path, losses)
    return db, run_dir, tmp_path


def test_find_and_declare_remedy(tmp_path):
    db, run_dir, _ = setup_kb_and_run(tmp_path, [2.0, 1.0, 0.5])
    remedy_id = find_remedy_id(db, "R-001", "réinitialisation LeCun de la couche k")
    assert remedy_id == "R-001-rem0"
    declared = declare_remedy(db, run_dir, "R-001", "réinitialisation LeCun de la couche k")
    assert declared == "R-001-rem0"
    conn = connect(db)
    assert conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0] == 1
    try:
        find_remedy_id(db, "R-001", "action inexistante")
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_verify_remedy_full_loop(tmp_path):
    db, run_dir, _ = setup_kb_and_run(tmp_path, [2.0, 1.0, 0.5])
    declare_remedy(db, run_dir, "R-001", "réinitialisation LeCun de la couche k")
    result = verify_remedy(db, run_dir, "R-001-rem0", epoch_applied=0)
    assert result["rule_id"] == "R-001"
    assert result["outcome"] == "amelioration"  # 1.0 < 0.9 × 2.0
    assert result["confidence"] == 1.0
    conn = connect(db)
    assert conn.execute("SELECT COUNT(*) FROM verifications").fetchone()[0] == 1


def test_causes_path_and_remaining_rules():
    from tests.synth import make_df, rows_for

    df = make_df(
        rows_for("blocks.1", "frac_dead", [0.0, 0.02, 0.05, 0.08]),
        rows_for("blocks.1", "grad_norm", [1.0, 0.5, 0.2, 0.05]),
        rows_for("blocks.0", "grad_norm", [1.0, 1.0, 1.0, 1.0]),
    )
    rules = load_rules(RULES_DIR)
    tree = build_tree(rules)
    path = causes_path(tree, df)
    assert path[0]["metric"] == "grad_norm"
    assert path[0]["anomaly"] is True
    rows = remaining_rules(tree, df, rules)
    assert any(r["rule_id"] == "R-001" and r["declenchee"] for r in rows)
    assert all(r["remedes"] for r in rows if r["declenchee"])


def test_path_dot_renders_questions_and_leaf():
    from tests.synth import healthy_df

    tree = build_tree(load_rules(RULES_DIR))
    dot = path_dot(tree, healthy_df())
    assert dot.startswith("digraph F {")
    assert "en anomalie" in dot
    assert "causes possibles" in dot
    assert dot.strip().endswith("}")


def test_rule_yaml_roundtrip_via_kb(tmp_path):
    """Les remèdes déclarés via l'interface existent bien dans le catalogue importé."""
    db, _, _ = setup_kb_and_run(tmp_path, [1.0])
    conn = connect(db)
    actions = {
        (rule_id, action)
        for rule_id, action in conn.execute("SELECT rule_id, action FROM remedies")
    }
    rule = yaml.safe_load((RULES_DIR / "r-001.yaml").read_text())
    for remedy in rule["remedes"]:
        assert ("R-001", remedy["action"]) in actions
