"""Moteur de règles B1 : déclenchement, silence sur run sain, coût du retard (B2)."""

from __future__ import annotations

from pathlib import Path

from tests.synth import healthy_df, make_df, rows_for

RULES_DIR = Path(__file__).parents[1] / "rules"


def test_r001_fires_on_dead_units_and_gradient_collapse():
    df = make_df(
        rows_for("blocks.0", "frac_dead", [0.0, 0.02, 0.05, 0.08]),
        rows_for("blocks.0", "grad_norm", [1.0, 0.5, 0.2, 0.05]),
    )
    from training_diag.engine.rules_engine import evaluate_rule, load_rule

    signals = evaluate_rule(load_rule(RULES_DIR / "r-001.yaml"), df)
    assert len(signals) == 1
    assert signals[0]["layer"] == "blocks.0"
    assert signals[0]["rule_id"] == "R-001"


def test_healthy_run_is_silent():
    """Aucune règle ne doit se déclencher sur un run sain (jalon J4)."""
    import tempfile

    from training_diag.engine.rules_engine import evaluate_run
    from training_diag.storage.parquet_store import RunStore

    with tempfile.TemporaryDirectory() as tmp:
        store = RunStore(Path(tmp) / "run-healthy")
        store.append(healthy_df().to_dict("records"))
        store.flush()
        signals = evaluate_run(RULES_DIR, Path(tmp) / "run-healthy")
    assert signals == []


def test_r003_any_condition_on_loss_only():
    from training_diag.engine.rules_engine import evaluate_rule, load_rule

    df = make_df(
        rows_for("model", "loss", [1.0, 1.0, 12.0]),
        rows_for("blocks.0", "grad_norm", [1.0, 1.0, 1.1]),
    )
    signals = evaluate_rule(load_rule(RULES_DIR / "r-003.yaml"), df)
    assert len(signals) == 1
    assert signals[0]["layer"] == "model"


def test_r007_theme_gap_and_freq_imbalance():
    from training_diag.engine.rules_engine import evaluate_rule, load_rule

    df = make_df(
        rows_for("model", "perf_theme", [0.9, 0.9, 0.9], theme=0),
        rows_for("model", "perf_theme", [0.1, 0.1, 0.1], theme=1),
        rows_for("model", "freq_theme", [0.7, 0.7, 0.7], theme=0),
        rows_for("model", "freq_theme", [0.05, 0.05, 0.05], theme=1),
    )
    signals = evaluate_rule(load_rule(RULES_DIR / "r-007.yaml"), df)
    assert len(signals) == 1
    assert signals[0]["rule_id"] == "R-007"


def test_r010_targets_first_layer_only():
    from training_diag.engine.rules_engine import evaluate_rule, load_rule

    df = make_df(
        rows_for("patch_embed", "grad_norm", [1.0, 0.2, 0.1]),
        rows_for("blocks.0", "grad_norm", [1.0, 1.0, 1.0]),
    )
    signals = evaluate_rule(load_rule(RULES_DIR / "r-010.yaml"), df)
    assert len(signals) == 1
    assert signals[0]["layer"] == "patch_embed"


def test_cost_of_delay_from_onset_epoch():
    """B2 : conditions réunies seulement à l'époque 2 → coût du retard = 200 steps."""
    from training_diag.engine.rules_engine import evaluate_rule, load_rule

    df = make_df(
        rows_for("blocks.0", "frac_dead", [0.0, 0.01, 0.03]),
        rows_for("blocks.0", "grad_norm", [1.0, 0.5, 0.05]),
    )
    signals = evaluate_rule(load_rule(RULES_DIR / "r-001.yaml"), df)
    assert signals[0]["epoch_onset_est"] == 2
    assert signals[0]["step_onset_est"] == 100
    assert signals[0]["step_detected"] == 300
    assert signals[0]["cost_of_delay_steps"] == 200


def test_severity_from_confidence():
    from training_diag.engine.rules_engine import _severity

    assert _severity(0.6) == "high"
    assert _severity(0.45) == "medium"
    assert _severity(0.25) == "low"


def test_r006_is_never_evaluated():
    from training_diag.engine.rules_engine import evaluate_rule, load_rule

    assert evaluate_rule(load_rule(RULES_DIR / "r-006.yaml"), healthy_df()) == []
