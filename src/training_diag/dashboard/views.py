"""Vues du dashboard : fonctions pures testables (A1-A3, maquettes dashboard).

`app.py` (Streamlit) n'est qu'un habillage mince de ces fonctions.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ALERT_COLORS = {"high": "#d62728", "medium": "#ff7f0e", "low": "#bcbd22"}
OK_COLOR = "#2ca02c"


def load_run(run_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """Charge les trajectoires et le meta.json d'un run."""
    run_dir = Path(run_dir)
    from training_diag.storage.parquet_store import read_trajectories

    df = read_trajectories(run_dir)
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return df, meta


def filter_metric(
    df: pd.DataFrame,
    metric: str,
    layer: str | None = None,
    theme: str | int | None = None,
) -> pd.DataFrame:
    """Filtre le format long : une métrique, une couche et un thème optionnels."""
    sub = df[df["metric"] == metric]
    if layer is not None:
        sub = sub[sub["layer"] == layer]
    if theme is not None and "theme" in sub.columns:
        sub = sub[sub["theme"] == str(theme)]
    return sub.sort_values(["step", "epoch"]) if len(sub) else sub


def alerts_panel_data(signals: list[dict], rules_meta: dict[str, dict] | None = None) -> list[dict]:
    """Lignes du panneau d'alertes : diagnostic, confiance, coût du retard, remèdes."""
    rules_meta = rules_meta or {}
    rows = []
    for signal in signals:
        rule = rules_meta.get(signal["rule_id"], {})
        rows.append(
            {
                "rule_id": signal["rule_id"],
                "nom": rule.get("nom", signal["rule_id"]),
                "cause_probable": rule.get("cause_probable", ""),
                "confiance": signal.get("confidence"),
                "severity": signal.get("severity", "low"),
                "couche": signal.get("layer"),
                "step_detection": signal.get("step_detected"),
                "cost_of_delay_steps": signal.get("cost_of_delay_steps", 0),
                "remedes": [r.get("action") for r in rule.get("remedes", [])],
            }
        )
    return rows


def build_graph_spec(
    df: pd.DataFrame, signals: list[dict], epoch: int | None = None
) -> str:
    """Graphe thèmes → couches en DOT (A1) : épaisseur = contribution, couleur = alerte.

    Nœuds : thèmes (ellipses) et couches (boîtes). Une arête thème→couche porte la
    contribution moyenne du thème dans la couche. Une couche en alerte est colorée.
    """
    sub = df[df["metric"] == "contribution"]
    if epoch is not None and "epoch" in sub.columns and len(sub):
        sub = sub[sub["epoch"] == epoch]
    signal_by_layer = {s["layer"]: s for s in signals}
    themes = sorted({str(t) for t in sub["theme"].dropna().unique()})
    layers = sorted({str(layer) for layer in sub["layer"].unique()})

    lines = ["digraph G {", '  rankdir="LR";']
    for theme in themes:
        lines.append(f'  "{theme}" [shape=ellipse];')
    for layer in layers:
        signal = signal_by_layer.get(layer)
        color = ALERT_COLORS.get(signal["severity"], OK_COLOR) if signal else OK_COLOR
        label = layer if not signal else f"{layer}\\n[{signal['rule_id']}]"
        lines.append(f'  "{layer}" [shape=box, color="{color}", penwidth=2, label="{label}"];')
    grouped = sub.groupby(["theme", "layer"])["value"].mean()
    for (theme, layer), value in grouped.items():
        width = max(0.5, min(4.0, float(value) * 4.0))
        lines.append(
            f'  "{theme}" -> "{layer}" [penwidth={width:.2f}, label="{float(value):.2f}"];'
        )
    lines.append("}")
    return "\n".join(lines)
