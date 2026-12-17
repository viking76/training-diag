"""Le run instrumenté bout-en-bout : complète, rejouable, déterministe (J1)."""

import copy

from training_diag.runner.train import run_training
from training_diag.storage.parquet_store import read_events, read_trajectories

TINY_CFG = {
    "out_dir": "runs",
    "seed": 0,
    "device": "cpu",
    "dataset": "synthetic",
    "themes": ["avion", "oiseau", "chat", "cheval", "navire"],
    "epochs": 2,
    "steps_per_epoch": 6,
    "batch_size": 8,
    "lr": 0.001,
    "model": {
        "img_size": 32,
        "patch_size": 8,
        "dim": 32,
        "depth": 2,
        "heads": 2,
        "mlp_ratio": 2,
        "n_classes": 5,
        "dropout": 0.0,
    },
    "sensors": {"sample_every_step": 2, "interval_steps": 100, "saturation_bound": 6.0},
}


def test_run_produces_trajectories_and_events(tmp_path):
    summary = run_training(copy.deepcopy(TINY_CFG), tmp_path)
    df = read_trajectories(summary["run_dir"])
    events = read_events(summary["run_dir"])
    assert len(df) > 0
    assert set(df["metric"]) >= {"act_norm", "frac_dead", "grad_norm", "loss", "freq_theme"}
    assert (df["epoch"] == 0).any() and (df["epoch"] == 1).any()
    assert len(events[events["kind"] == "epoch_summary"]) == 2  # 2 époques
    assert summary["steps"] == 12


def test_run_is_reproducible_same_seed(tmp_path):
    """J1 : à seed fixe, deux runs donnent les mêmes trajectoires."""
    first = run_training(copy.deepcopy(TINY_CFG), tmp_path)
    second = run_training(copy.deepcopy(TINY_CFG), tmp_path)
    df1 = read_trajectories(first["run_dir"])
    df2 = read_trajectories(second["run_dir"])
    assert df1.equals(df2)
    assert first["losses"] == second["losses"]
