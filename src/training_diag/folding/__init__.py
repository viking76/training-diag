"""Paquet training_diag.folding : générateur d'arbres macro/mini (G1)."""

from training_diag.folding.generator import (
    GENERATOR_VERSION,
    build_and_evaluate,
    build_tree,
    evaluate_tree,
    generate_from_dir,
    rules_hash,
    save_version,
)

__all__ = [
    "GENERATOR_VERSION",
    "build_and_evaluate",
    "build_tree",
    "evaluate_tree",
    "generate_from_dir",
    "rules_hash",
    "save_version",
]
