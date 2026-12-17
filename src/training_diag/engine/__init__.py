"""Paquet training_diag.engine : motifs B1, évaluation des règles, alertes."""

from training_diag.engine.motifs import OPS, epoch_series, onset_epoch, slope_per_epoch
from training_diag.engine.rules_engine import evaluate_rule, evaluate_run, load_rule

__all__ = [
    "OPS",
    "epoch_series",
    "evaluate_rule",
    "evaluate_run",
    "load_rule",
    "onset_epoch",
    "slope_per_epoch",
]
