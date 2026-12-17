"""Paquet training_diag.kb : schéma, import YAML, confiance, vérifications, CLI."""

from training_diag.kb.confidence import update_confidence
from training_diag.kb.importer import import_rules, load_rules, register_run
from training_diag.kb.schema import connect
from training_diag.kb.verify import (
    mean_loss,
    record_application,
    record_verification,
    verdict,
)

__all__ = [
    "connect",
    "import_rules",
    "load_rules",
    "mean_loss",
    "record_application",
    "record_verification",
    "register_run",
    "update_confidence",
    "verdict",
]
