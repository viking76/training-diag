"""Générateur de folding G1 : arbre de décision induit des règles actives.

L'arbre macro regroupe les règles par métrique : chaque nœud teste « la métrique est-
elle en anomalie ? » (une des conditions qui la mentionnent, sur n'importe quelle
couche qui la porte). Les feuilles sont des règles ; l'évaluation finale d'une feuille
rejoue la règle complète via le moteur — l'arbre ne peut donc rien inventer, seulement
raccourcir le chemin. Test de non-régression J7 : mêmes détections que le moteur.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from training_diag.engine.motifs import OPS, epoch_series
from training_diag.engine.rules_engine import evaluate_rule
from training_diag.kb.importer import load_rules

GENERATOR_VERSION = "g1-0.1.0"


def _condition_snapshots(rules: list[dict], metric: str) -> list[dict]:
    """Toutes les variantes (op, valeur, portée) posées sur la métrique, dédupliquées."""
    seen: dict[str, dict] = {}
    for rule in rules:
        for cond in rule.get("detect", {}).get("conditions", []) or []:
            if cond.get("metric") == metric:
                key = json.dumps(cond, sort_keys=True)
                seen.setdefault(key, dict(cond))
    return list(seen.values())


def _metrics_of(rules: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for rule in rules:
        for cond in rule.get("detect", {}).get("conditions", []) or []:
            seen.setdefault(cond["metric"], None)
    return list(seen)


def _split_score(metric: str, rules: list[dict]) -> int:
    """Équilibre du split : max(nombre de règles qui testent la métrique × celles qui non)."""
    with_metric = sum(
        1
        for r in rules
        if any(c["metric"] == metric for c in r.get("detect", {}).get("conditions", []) or [])
    )
    return min(with_metric, len(rules) - with_metric)


def build_tree(rules: list[dict]) -> dict:
    """Induction gloutonne : à chaque nœud, la métrique qui sépare le mieux les règles."""
    rules = [r for r in rules if r.get("detect") and r["detect"].get("conditions")]
    return _build_node(rules)


def _build_node(rules: list[dict]) -> dict:
    if len(rules) <= 1:
        return {"type": "leaf", "rules": [r["id"] for r in rules]}
    metrics = sorted(_metrics_of(rules), key=lambda m: (-_split_score(m, rules), m))
    metric = metrics[0]
    yes = [r for r in rules if _condition_snapshots([r], metric)]
    no = [r for r in rules if not _condition_snapshots([r], metric)]
    if not no or not yes:
        return {"type": "leaf", "rules": [r["id"] for r in rules]}
    return {
        "type": "node",
        "metric": metric,
        "conditions": _condition_snapshots(yes, metric),
        "yes": _build_node(yes),
        "no": _build_node(no),
    }


def _metric_in_anomaly(df: pd.DataFrame, conditions: list[dict]) -> bool:
    """Le nœud teste une métrique : vrai si une de ses variantes est en anomalie."""
    for condition in conditions:
        metric = condition["metric"]
        layers = sorted(df[df["metric"] == metric]["layer"].unique())
        fn = OPS[condition["op"]]
        for layer in layers:
            layer_df = df[df["layer"] == layer]
            series = epoch_series(layer_df, layer, metric)
            if not series.empty and fn(series, condition, layer_df):
                return True
    return False


def evaluate_tree(tree: dict, df: pd.DataFrame, rules: list[dict]) -> list[dict]:
    """Descend l'arbre, puis rejoue la règle complète à la feuille (garde anti-faux positifs)."""
    node = tree
    while node["type"] == "node":
        branch = "yes" if _metric_in_anomaly(df, node["conditions"]) else "no"
        node = node[branch]
    by_id = {r["id"]: r for r in rules}
    signals: list[dict] = []
    for rule_id in node.get("rules", []):
        rule = by_id.get(rule_id)
        if rule is not None:
            signals.extend(evaluate_rule(rule, df))
    return signals


def build_and_evaluate(rules: list[dict], df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Construit l'arbre puis l'évalue ; renvoie (arbre, signaux)."""
    tree = build_tree(rules)
    return tree, evaluate_tree(tree, df, rules)


def rules_hash(rules_dir: str | Path) -> str:
    h = hashlib.sha256()
    for path in sorted(Path(rules_dir).glob("*.yaml")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def save_version(
    conn: sqlite3.Connection, tree: dict, rules_dir: str | Path, out_path: str | Path
) -> str:
    """Versionne l'artefact dérivé (G3, table folding_versions)."""
    folding_id = f"folding-{rules_hash(rules_dir)[:12]}"
    path = Path(out_path)
    path.write_text(json.dumps(tree, ensure_ascii=False, indent=2))
    conn.execute(
        """INSERT INTO folding_versions (folding_id, generated_at, generator_version,
           rules_hash, artifact_path) VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(folding_id) DO UPDATE SET artifact_path=excluded.artifact_path""",
        (
            folding_id,
            datetime.now(UTC).isoformat(timespec="seconds"),
            GENERATOR_VERSION,
            rules_hash(rules_dir),
            str(path),
        ),
    )
    conn.commit()
    return folding_id


def generate_from_dir(
    rules_dir: str | Path, out_path: str | Path, conn: sqlite3.Connection | None = None
) -> dict:
    """Pipeline complet : règles YAML → arbre → artefact JSON (+ version en base)."""
    rules = load_rules(rules_dir)
    tree = build_tree(rules)
    if conn is not None:
        save_version(conn, tree, rules_dir, out_path)
    else:
        Path(out_path).write_text(json.dumps(tree, ensure_ascii=False, indent=2))
    return tree


def load_tree(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
