"""Runs de provocation : les paramètres `provocation:` sont appliqués par le runner (P4/P8)."""

from __future__ import annotations

import copy
from pathlib import Path

from tests.test_runner import TINY_CFG
from training_diag.runner.train import run_training
from training_diag.storage.parquet_store import read_trajectories


def test_imbalance_shifts_theme_frequencies(tmp_path):
    """Provocation R-007 : un thème domine, les autres sont rares dans les batchs."""
    cfg = {
        **copy.deepcopy(TINY_CFG),
        "provocation": {"imbalance": 0.9},
        "sensors": {"sample_every_step": 1, "interval_steps": 100},
    }
    summary = run_training(cfg, tmp_path)
    df = read_trajectories(summary["run_dir"])
    freqs = df[(df["metric"] == "freq_theme") & (df["epoch"] == 0)]
    last_step = freqs["step"].max()
    ratio = freqs[freqs["step"] == last_step]["value"].max() / freqs[
        freqs["step"] == last_step
    ]["value"].min()
    assert ratio > 10  # 90 % / 2.5 % attendus


def test_init_noise_changes_and_is_deterministic(tmp_path):
    """Provocation R-001 : init dégradée ≠ init saine, et reproductible à seed fixe."""
    cfg = {**copy.deepcopy(TINY_CFG), "provocation": {"init_noise": 1.0}}
    first = run_training(copy.deepcopy(cfg), tmp_path)
    second = run_training(copy.deepcopy(cfg), tmp_path)
    assert first["losses"] == second["losses"]
    healthy = run_training({**copy.deepcopy(TINY_CFG)}, tmp_path)
    assert first["losses"] != healthy["losses"]


def test_provocation_recorded_in_meta(tmp_path):
    import json

    cfg = {**copy.deepcopy(TINY_CFG), "provocation": {"imbalance": 0.9}}
    summary = run_training(cfg, tmp_path)
    meta = json.loads((Path(summary["run_dir"]) / "meta.json").read_text())
    assert meta["provocation"] == {"imbalance": 0.9}
