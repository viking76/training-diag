"""Helper de test : construction de trajectoires synthétiques (format long Parquet)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from training_diag.storage.parquet_store import TRAJ_COLUMNS, RunStore


def make_run_with_loss(tmp_path: Path, losses: list[float], run_id: str = "run-x") -> Path:
    """Run minimal ne contenant que la perte, une valeur par époque."""
    run_dir = Path(tmp_path) / run_id
    store = RunStore(run_dir, meta={"run_id": run_id, "themes": ["avion"]})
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
                    "value": float(loss),
                    "cadence": 500,
                }
            ]
        )
    store.flush()
    store.close()
    return run_dir


def rows_for(layer, metric, values, step0=100, theme=None, head=None):
    """Une ligne par époque ; `values` = liste indexée par époque."""
    return [
        {
            "step": step0 * (epoch + 1),
            "epoch": epoch,
            "layer": layer,
            "metric": metric,
            "theme": None if theme is None else str(theme),
            "head": head,
            "value": float(v),
            "cadence": 500,
        }
        for epoch, v in enumerate(values)
    ]


def make_df(*groups) -> pd.DataFrame:
    """`groups` : listes d'enregistrements produites par `rows_for`."""
    records = [rec for group in groups for rec in group]
    return pd.DataFrame(records, columns=TRAJ_COLUMNS)


def healthy_df(n_epochs=3):
    """Run sain : toutes les métriques couvertes, constantes, équilibrées."""
    layers = ["blocks.0"]
    groups = []
    for layer in layers:
        groups += [
            rows_for(layer, "frac_dead", [0.0] * n_epochs),
            rows_for(layer, "grad_norm", [1.0] * n_epochs),
            rows_for(layer, "act_norm", [1.0] * n_epochs),
            rows_for(layer, "frac_saturated", [0.0] * n_epochs),
            rows_for(layer, "eff_rank", [5.0] * n_epochs),
            rows_for(layer, "contribution", [0.1, 0.1, 0.1], theme=0),
            rows_for(layer, "contribution", [0.1, 0.1, 0.1], theme=1),
            rows_for(layer, "repr_angle", [45.0] * n_epochs, theme="0/1"),
        ]
    groups += [
        rows_for("model", "loss", [2.0, 1.5, 1.2]),
        rows_for("model", "freq_theme", [0.5, 0.5, 0.5], theme=0),
        rows_for("model", "freq_theme", [0.5, 0.5, 0.5], theme=1),
        rows_for("model", "perf_theme", [0.5, 0.5, 0.5], theme=0),
        rows_for("model", "perf_theme", [0.5, 0.5, 0.5], theme=1),
    ]
    return make_df(*groups)
