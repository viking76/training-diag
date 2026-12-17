"""Évaluation des règles sur un run : signaux, coût du retard, sévérité (B1-B2, B7).

Sémantique v1 (docs/catalogue-c1.md, annexe A de la pré-spec) :
- `detect.scope: layer` — toutes les conditions (ET) doivent être vraies sur la même
  couche ; `layer: same` (défaut) vise la couche candidate, `layer: any` n'est utilisé
  que dans les règles `any_condition` ;
- `detect.scope: attention` — idem, restreint aux couches `*.attn` ;
- `detect.scope: model` — conditions évaluées sur les enregistrements de couche
  `model` (agrégats thématiques) ;
- `detect.any_condition: true` — chaque condition est évaluée indépendamment, le
  déclenchement a lieu dès qu'une condition est vraie (R-003).
`detect: null` (R-006, JEPA v1.x) ne produit jamais de signal.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from training_diag.engine.motifs import evaluate_layer_conditions, onset_epoch
from training_diag.kb.importer import load_rules

MODEL_LAYER = "model"
SEVERITY_TIERS = [(0.5, "high"), (0.3, "medium")]


def _severity(confidence: float) -> str:
    for threshold, level in SEVERITY_TIERS:
        if confidence >= threshold:
            return level
    return "low"


def _attn_layers(df: pd.DataFrame) -> list[str]:
    return sorted({str(layer) for layer in df["layer"].unique() if ".attn" in str(layer)})


def _first_layer(df: pd.DataFrame) -> str | None:
    layers = [str(layer) for layer in df["layer"].unique()]
    return "patch_embed" if "patch_embed" in layers else (sorted(layers)[0] if layers else None)


def _layers_with_metric(df: pd.DataFrame, metric: str) -> list[str]:
    return sorted({str(layer) for layer in df[df["metric"] == metric]["layer"].unique()})


def _condition_layer_df(
    df: pd.DataFrame, cond: dict, rule_scope: str, candidate: str | None
) -> pd.DataFrame:
    """DataFrame d'une seule couche sur laquelle évaluer une condition."""
    scope = cond.get("scope", rule_scope)
    if scope == "model":
        sub = df[df["layer"] == MODEL_LAYER]
        return sub if not sub.empty else df
    layer = cond.get("layer")
    if layer and layer not in ("same", "any"):
        sub = df[df["layer"] == layer]
        return sub if not sub.empty else df
    if candidate is None:
        return df
    sub = df[df["layer"] == candidate]
    return sub if not sub.empty else df


def _condition_true(df: pd.DataFrame, cond: dict, rule_scope: str, candidate: str | None) -> bool:
    layer_df = _condition_layer_df(df, cond, rule_scope, candidate)
    if layer_df.empty:
        return False
    ok, _ = evaluate_layer_conditions(layer_df, [cond])
    return ok


def _candidate_layers(df: pd.DataFrame, rule: dict) -> list[str]:
    detect = rule["detect"]
    scope = detect.get("scope", "layer")
    if scope == "model":
        return [MODEL_LAYER]
    if scope == "attention":
        return _attn_layers(df)
    if detect.get("layer_selector") == "first":
        first = _first_layer(df)
        return [first] if first else []
    metrics = {c["metric"] for c in detect["conditions"]}
    per_metric = [_layers_with_metric(df, m) for m in metrics]
    sets = [set(layers) for layers in per_metric if layers]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def _signal(rule: dict, df: pd.DataFrame, layer: str, conditions: list[dict]) -> dict:
    layer_df = df[df["layer"] == layer] if layer != MODEL_LAYER else df[df["layer"] == MODEL_LAYER]
    if layer_df.empty:
        layer_df = df
    epoch = onset_epoch(layer_df, conditions)
    steps = df["step"].dropna()
    last_step = int(steps.max()) if len(steps) else 0
    onset_step = 0
    if epoch is not None:
        at = df[df["epoch"] <= epoch]["step"].dropna()
        onset_step = int(at.min()) if len(at) else 0
    confidence = float(rule.get("confiance_initiale", 0.3))
    return {
        "rule_id": rule["id"],
        "layer": layer,
        "confidence": confidence,
        "severity": _severity(confidence),
        "step_detected": last_step,
        "epoch_onset_est": epoch,
        "step_onset_est": onset_step,
        "cost_of_delay_steps": max(last_step - onset_step, 0),
    }


def evaluate_rule(rule: dict, df: pd.DataFrame) -> list[dict]:
    """Évalue une règle sur les trajectoires ; renvoie les signaux déclenchés (B1)."""
    detect = rule.get("detect")
    if not detect or df.empty:
        return []
    conditions = detect.get("conditions", [])
    scope = detect.get("scope", "layer")

    if detect.get("any_condition"):
        signals = []
        for cond in conditions:
            layers = (
                [MODEL_LAYER]
                if cond.get("scope", scope) == "model"
                else (_layers_with_metric(df, cond["metric"]) or [None])
            )
            for layer in layers:
                if _condition_true(df, cond, scope, layer):
                    signals.append(_signal(rule, df, layer or MODEL_LAYER, [cond]))
                    break
        return signals

    signals = []
    for candidate in _candidate_layers(df, rule):
        if all(_condition_true(df, c, scope, candidate) for c in conditions):
            signals.append(_signal(rule, df, candidate, conditions))
    return signals


def evaluate_run(rules_dir: str | Path, run_dir: str | Path) -> list[dict]:
    """Évalue toutes les règles actives d'un dossier sur les trajectoires d'un run."""
    from training_diag.storage.parquet_store import read_trajectories

    df = read_trajectories(run_dir)
    signals: list[dict] = []
    for rule in load_rules(rules_dir):
        if rule.get("detect") is None:
            continue
        signals.extend(evaluate_rule(rule, df))
    return signals


def load_rule(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())
