"""Générateur de folding G1 : arbre induit + non-régression vs moteur (J7)."""

from __future__ import annotations

import json
from pathlib import Path

from tests.synth import healthy_df, make_df, rows_for

from training_diag.folding.generator import (
    build_and_evaluate,
    build_tree,
    evaluate_tree,
    generate_from_dir,
    rules_hash,
)
from training_diag.kb.importer import load_rules
from training_diag.kb.schema import connect

REPO = Path(__file__).parents[1]
RULES_DIR = REPO / "rules"


def r001_df():
    """Run de provocation R-001 : anomalie sur blocks.1, première couche saine."""
    return make_df(
        rows_for("blocks.1", "frac_dead", [0.0, 0.02, 0.05, 0.08]),
        rows_for("blocks.1", "grad_norm", [1.0, 0.5, 0.2, 0.05]),
        rows_for("blocks.0", "frac_dead", [0.0, 0.0, 0.0, 0.0]),
        rows_for("blocks.0", "grad_norm", [1.0, 1.0, 1.0, 1.0]),
    )


def r007_df():
    return make_df(
        rows_for("model", "perf_theme", [0.9, 0.9, 0.9], theme=0),
        rows_for("model", "perf_theme", [0.1, 0.1, 0.1], theme=1),
        rows_for("model", "freq_theme", [0.7, 0.7, 0.7], theme=0),
        rows_for("model", "freq_theme", [0.05, 0.05, 0.05], theme=1),
    )


def test_build_tree_separates_rules():
    rules = load_rules(RULES_DIR)
    tree = build_tree(rules)
    assert tree["type"] == "node"
    leaves = []

    def collect(node):
        if node["type"] == "leaf":
            leaves.extend(node["rules"])
        else:
            collect(node["yes"])
            collect(node["no"])

    collect(tree)
    assert len(leaves) >= 2
    assert len(set(leaves)) == len(leaves)


def test_no_regression_against_engine():
    """L'arbre retrouve exactement les détections du moteur (J7)."""
    import tempfile

    from training_diag.engine.rules_engine import evaluate_run
    from training_diag.storage.parquet_store import RunStore

    rules = load_rules(RULES_DIR)
    dfs = {"r001": r001_df(), "r007": r007_df(), "healthy": healthy_df()}
    for name, df in dfs.items():
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "run")
            store.append(df.to_dict("records"))
            store.flush()
            expected = {s["rule_id"] for s in evaluate_run(RULES_DIR, Path(tmp) / "run")}
        _, signals = build_and_evaluate(rules, df)
        got = {s["rule_id"] for s in signals}
        assert got == expected, f"folding ≠ moteur sur {name} : {got} vs {expected}"


def test_rules_hash_changes_with_content(tmp_path):
    custom = tmp_path / "rules"
    custom.mkdir()
    for path in RULES_DIR.glob("*.yaml"):
        (custom / path.name).write_text(path.read_text())
    h1 = rules_hash(custom)
    text = (custom / "r-001.yaml").read_text()
    text = text.replace("confiance_initiale: 0.4", "confiance_initiale: 0.41")
    (custom / "r-001.yaml").write_text(text)
    assert rules_hash(custom) != h1


def test_generate_and_version(tmp_path):
    conn = connect(tmp_path / "kb.sqlite")
    out = tmp_path / "folding.json"
    tree = generate_from_dir(RULES_DIR, out, conn)
    assert out.exists()
    assert json.loads(out.read_text()) == tree
    row = conn.execute("SELECT folding_id, artifact_path FROM folding_versions").fetchone()
    assert row[0].startswith("folding-")
    assert row[1] == str(out)


def test_evaluate_tree_with_unknown_leaf_rule_is_safe(tmp_path):
    rules = load_rules(RULES_DIR)
    tree = build_tree(rules)
    empty = healthy_df().iloc[0:0]
    assert evaluate_tree(tree, empty, rules) == []
