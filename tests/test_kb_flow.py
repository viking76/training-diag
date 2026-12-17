"""Boucle complète D4/D5 : application déclarée → vérification → confiance (J5)."""

from __future__ import annotations

from pathlib import Path

from training_diag.kb.importer import import_rules
from training_diag.kb.schema import connect
from training_diag.kb.verify import (
    mean_loss,
    record_application,
    record_verification,
    verdict,
)
from training_diag.storage.parquet_store import RunStore

REPO = Path(__file__).parents[1]
RULES_DIR = REPO / "rules"


def make_run_with_loss(tmp_path: Path, losses: list[float]) -> tuple[str, Path]:
    run_dir = tmp_path / "run-x"
    store = RunStore(run_dir, meta={"run_id": "run-x", "themes": ["avion"]})
    for epoch, loss in enumerate(losses):
        store.append(
            [
                {
                    "step": 100 * (epoch + 1),
                    "epoch": epoch,
                    "layer": "model",
                    "metric": "loss",
                    "theme": None,
                    "head": None,
                    "value": loss,
                    "cadence": 500,
                }
            ]
        )
    store.flush()
    store.close()
    return "run-x", run_dir


def setup_kb(tmp_path: Path):
    conn = connect(tmp_path / "kb.sqlite")
    import_rules(conn, RULES_DIR)
    return conn


def test_verdict_thresholds():
    assert verdict(1.0, 0.85) == "amelioration"
    assert verdict(1.0, 1.15) == "aggravation"
    assert verdict(1.0, 1.0) == "stagnation"
    assert verdict(1.0, 0.95) == "stagnation"


def test_mean_loss_from_parquet(tmp_path):
    _, run_dir = make_run_with_loss(tmp_path, [2.0, 1.0, 0.5])
    assert mean_loss(run_dir, 0, 2) == (2.0 + 1.0 + 0.5) / 3
    assert mean_loss(run_dir, 1, 1) == 1.0


def test_verification_updates_confidence_and_outcomes(tmp_path):
    conn = setup_kb(tmp_path)
    run_id, _ = make_run_with_loss(tmp_path, [2.0, 1.0, 0.5])
    app_id = record_application(conn, run_id, "R-001-rem0")

    first = record_verification(
        conn, run_id, "R-001-rem0", before=2.0, after=1.0, before_path="a", after_path="b"
    )
    assert first["outcome"] == "amelioration"
    assert first["matched_prediction"] is True  # argmax prédit = amelioration (0.6)
    assert first["confidence"] == 1.0

    second = record_verification(conn, run_id, "R-001-rem0", before=1.0, after=1.05)
    assert second["outcome"] == "stagnation"
    assert second["matched_prediction"] is False
    assert second["confidence"] == 0.5

    row = conn.execute(
        "SELECT confidence, n_verified FROM rules WHERE rule_id = 'R-001'"
    ).fetchone()
    assert row == (0.5, 2)
    counts = dict(
        conn.execute(
            "SELECT outcome, observed_count FROM possible_outcomes WHERE remedy_id = 'R-001-rem0'"
        ).fetchall()
    )
    assert counts == {"amelioration": 1, "stagnation": 1, "aggravation": 0}
    assert conn.execute("SELECT COUNT(*) FROM verifications").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM evidence").fetchone()[0] == 2
    assert conn.execute("SELECT app_id FROM applications").fetchone()[0] == app_id


def test_verification_requires_declared_application(tmp_path):
    conn = setup_kb(tmp_path)
    try:
        record_verification(conn, "run-x", "R-001-rem0", before=1.0, after=0.5)
        raised = False
    except ValueError:
        raised = True
    assert raised
