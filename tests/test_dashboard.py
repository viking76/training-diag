"""Dashboard : vues pures (filtres, graphe DOT, panneau d'alertes)."""

from __future__ import annotations

from tests.synth import make_df, rows_for

from training_diag.dashboard.views import (
    alerts_panel_data,
    build_graph_spec,
    filter_metric,
    load_run,
)


def make_contribution_df():
    return make_df(
        rows_for("blocks.0", "contribution", [0.8, 0.8, 0.8], theme=0),
        rows_for("blocks.0", "contribution", [0.3, 0.3, 0.3], theme=1),
        rows_for("blocks.1", "contribution", [0.2, 0.2, 0.2], theme=0),
    )


def test_filter_metric_layer_and_theme():
    df = make_contribution_df()
    sub = filter_metric(df, "contribution", layer="blocks.0", theme=0)
    assert len(sub) == 3
    assert (sub["layer"] == "blocks.0").all()
    assert (sub["theme"] == "0").all()


def test_filter_metric_empty_result():
    assert filter_metric(make_contribution_df(), "inconnue").empty


def test_build_graph_spec_nodes_edges_and_alert_color():
    df = make_contribution_df()
    signals = [{"layer": "blocks.0", "severity": "high", "rule_id": "R-005"}]
    dot = build_graph_spec(df, signals, epoch=2)
    assert '"0"' in dot and '"1"' in dot
    assert '"blocks.0"' in dot and '"blocks.1"' in dot
    assert '"0" -> "blocks.0"' in dot
    assert "#d62728" in dot  # alerte haute
    assert "[R-005]" in dot
    assert dot.strip().endswith("}")


def test_alerts_panel_data_fields():
    rules_meta = {
        "R-005": {
            "nom": "conflit de capacité",
            "cause_probable": "couche sous-dimensionnée",
            "remedes": [{"action": "élargir la dimension"}],
        }
    }
    signals = [
        {
            "rule_id": "R-005",
            "layer": "blocks.0",
            "confidence": 0.3,
            "severity": "medium",
            "step_detected": 300,
            "cost_of_delay_steps": 200,
        }
    ]
    rows = alerts_panel_data(signals, rules_meta)
    assert rows[0]["nom"] == "conflit de capacité"
    assert rows[0]["remedes"] == ["élargir la dimension"]
    assert rows[0]["cost_of_delay_steps"] == 200
    assert alerts_panel_data(signals, {})[0]["nom"] == "R-005"


def test_load_run_missing_meta(tmp_path):
    from training_diag.storage.parquet_store import RunStore

    store = RunStore(tmp_path / "run-a", meta={"seed": 1})
    store.flush()
    store.close()
    _, meta = load_run(tmp_path / "run-a")
    assert meta["seed"] == 1
