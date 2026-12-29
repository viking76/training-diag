"""Vues du dashboard : fonctions pures testables (A1-A3, maquettes dashboard).

`app.py` (Streamlit) n'est qu'un habillage mince de ces fonctions.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ALERT_COLORS = {"high": "#d62728", "medium": "#ff7f0e", "low": "#bcbd22"}
OK_COLOR = "#2ca02c"


def load_run(run_dir: str | Path, max_points: int = 1_000_000) -> tuple[pd.DataFrame, dict]:
    """Charge les trajectoires et le meta.json d'un run, sous-échantillonnées si > 10⁶ points."""
    run_dir = Path(run_dir)
    from training_diag.storage.parquet_store import read_trajectories

    df = read_trajectories(run_dir)
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return decimate(df, max_points), meta


def decimate(df: pd.DataFrame, max_points: int = 1_000_000) -> pd.DataFrame:
    """Sous-échantillonnage uniforme des trajectoires pour l'affichage (lecture paresseuse).

    Garde 1 ligne tous les n, en préservant la dernière (l'état le plus récent).
    """
    if len(df) <= max_points:
        return df
    stride = -(-len(df) // max_points)
    return pd.concat([df.iloc[::stride], df.iloc[[-1]]]).drop_duplicates().reset_index(drop=True)


def overlay_cam(image, cam, alpha: float = 0.4):
    """Superpose une carte Grad-CAM sur une image (vue A3, testable sans Streamlit).

    `image` : (H, W, 3) en 0-255 ; `cam` : (h, w) quelconque, normalisée ici.
    Renvoie (H, W, 3) : la carte, rééchantillonnée au plus proche voisin, teinte
    les zones chaudes en rouge avec l'opacité `alpha`.
    """
    import numpy as np

    img = np.asarray(image, dtype=float)
    heat = np.asarray(cam, dtype=float)
    heat = heat - heat.min()
    peak = heat.max()
    heat = heat / peak if peak > 0 else heat
    h_ratio = img.shape[0] // heat.shape[0]
    w_ratio = img.shape[1] // heat.shape[1]
    up = heat.repeat(h_ratio, axis=0).repeat(w_ratio, axis=1)
    up = np.pad(up, ((0, img.shape[0] - up.shape[0]), (0, img.shape[1] - up.shape[1])))
    out = img.copy()
    out[..., 0] = (1 - alpha * up) * out[..., 0] + alpha * up * 255
    return out.clip(0, 255).astype(np.uint8)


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


# --- Boucle remèdes D4/D5 -------------------------------------------------------


def find_remedy_id(db: str | Path, rule_id: str, action: str) -> str:
    """Retrouve l'identifiant d'un remède par règle + texte d'action."""
    from training_diag.kb.schema import connect

    conn = connect(db)
    row = conn.execute(
        "SELECT remedy_id FROM remedies WHERE rule_id = ? AND action = ?",
        (rule_id, action),
    ).fetchone()
    conn.close()
    if row is None:
        raise ValueError(f"remède introuvable : {rule_id} / « {action} » (import-rules fait ?)")
    return row[0]


def declare_remedy(db: str | Path, run_dir: str | Path, rule_id: str, action: str) -> str:
    """D4 : l'humain applique le remède hors logiciel puis le déclare ici.

    Le run est enregistré (upsert) s'il ne l'était pas déjà — la vérification D5
    joint l'application à la table `runs`.
    """
    import json

    from training_diag.kb.importer import register_run
    from training_diag.kb.schema import connect
    from training_diag.kb.verify import record_application

    conn = connect(db)
    register_run(conn, run_dir)
    run_id = json.loads((Path(run_dir) / "meta.json").read_text())["run_id"]
    remedy_id = find_remedy_id(db, rule_id, action)
    record_application(conn, run_id, remedy_id)
    return remedy_id


def verify_remedy(
    db: str | Path, run_dir: str | Path, remedy_id: str, epoch_applied: int, n_epochs: int = 1
) -> dict:
    """D5 : compare la perte moyenne de l'époque d'application aux n époques suivantes."""
    from training_diag.kb.schema import connect
    from training_diag.kb.verify import mean_loss, record_verification

    conn = connect(db)
    run_id = conn.execute(
        "SELECT r.run_id FROM applications a JOIN runs r ON r.run_id = a.run_id"
        " WHERE a.remedy_id = ? ORDER BY a.app_id DESC LIMIT 1",
        (remedy_id,),
    ).fetchone()[0]
    before = mean_loss(run_dir, epoch_applied, epoch_applied)
    after = mean_loss(run_dir, epoch_applied + 1, epoch_applied + n_epochs)
    return record_verification(conn, run_id, remedy_id, before=before, after=after)


# --- Navigation folding G1 ------------------------------------------------------


def causes_path(tree: dict, df: pd.DataFrame) -> list[dict]:
    """Questions traversées dans l'arbre pour ce run : « quelles causes restent possibles ?»"""
    from training_diag.folding.generator import _metric_in_anomaly

    path: list[dict] = []
    node = tree
    while node["type"] == "node":
        anomaly = _metric_in_anomaly(df, node["conditions"])
        path.append({"metric": node["metric"], "anomaly": anomaly})
        node = node["yes" if anomaly else "no"]
    return path


def remaining_rules(tree: dict, df: pd.DataFrame, rules: list[dict]) -> list[dict]:
    """Règles encore possibles à la feuille atteinte (fiches lisible : id, nom, cause)."""
    from training_diag.folding.generator import evaluate_tree

    fired = {s["rule_id"] for s in evaluate_tree(tree, df, rules)}
    by_id = {r["id"]: r for r in rules}
    path = causes_path(tree, df)
    node = tree
    for step in path:
        node = node["yes" if step["anomaly"] else "no"]
    candidates = [by_id[rule_id] for rule_id in node.get("rules", []) if rule_id in by_id]
    return [
        {
            "rule_id": rule["id"],
            "nom": rule.get("nom", ""),
            "cause_probable": rule.get("cause_probable", ""),
            "declenchee": rule["id"] in fired,
            "remedes": [r.get("action") for r in rule.get("remedes", [])],
        }
        for rule in candidates
    ]


def path_dot(tree: dict, df: pd.DataFrame) -> str:
    """Graphe DOT du chemin suivi dans l'arbre : questions + feuille finale."""
    from training_diag.folding.generator import _metric_in_anomaly

    lines = ["digraph F {", '  rankdir="TB";']
    node = tree
    parent_id: str | None = None
    while node["type"] == "node":
        anomaly = _metric_in_anomaly(df, node["conditions"])
        node_id = f"q{len(lines)}"
        color = ALERT_COLORS["high"] if anomaly else OK_COLOR
        label = f"{node['metric']} en anomalie ?\\n{'OUI' if anomaly else 'NON'}"
        lines.append(f'  "{node_id}" [shape=diamond, color="{color}", label="{label}"];')
        if parent_id is not None:
            lines.append(f'  "{parent_id}" -> "{node_id}";')
        parent_id = node_id
        node = node["yes" if anomaly else "no"]
    leaf_rules = ", ".join(node.get("rules", [])) or "aucune"
    lines.append(f'  "leaf" [shape=box, label="causes possibles\\n{leaf_rules}"];')
    if parent_id is not None:
        lines.append(f'  "{parent_id}" -> "leaf";')
    lines.append("}")
    return "\n".join(lines)
