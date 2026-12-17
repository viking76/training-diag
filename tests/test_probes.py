"""Sondes D2 : collecte d'activations, rang effectif, angle, mesures par thème (J2)."""

from __future__ import annotations

import torch

from training_diag.model.vit import MiniViT, ViTConfig
from training_diag.probes import ProbeSet, collect_activations, eff_rank, repr_angle

TINY = ViTConfig(img_size=32, patch_size=8, dim=32, depth=2, heads=2, n_classes=3)


def test_collect_activations_shapes():
    model = MiniViT(TINY)
    images = torch.randn(6, 3, 32, 32)
    layers = [("blocks.0", model.blocks[0]), ("blocks.1", model.blocks[1])]
    acts = collect_activations(model, layers, images, batch_size=4)
    assert set(acts) == {"blocks.0", "blocks.1"}
    assert acts["blocks.0"].shape == (6, 16 * 32)
    assert acts["blocks.1"].shape == (6, 16 * 32)


def test_collect_activations_restores_training_mode():
    model = MiniViT(TINY)
    model.train()
    collect_activations(model, [("blocks.0", model.blocks[0])], torch.randn(2, 3, 32, 32))
    assert model.training


def test_eff_rank_distinguishes_collapsed_and_rich():
    collapsed = torch.randn(50, 8) @ torch.ones(8, 8)  # rang 1
    rich = torch.eye(8).repeat(5, 1) + 0.01 * torch.randn(40, 8)
    assert eff_rank(collapsed) < 1.5
    assert eff_rank(rich) > 5.0


def test_repr_angle_zero_for_same_centroid():
    act = torch.randn(20, 8)
    labels = torch.zeros(20, dtype=torch.long)
    assert repr_angle(act, labels, 0, 0) <= 1e-2  # erreur de flottant sur acos(≈1)


def test_probeset_measures_separated_themes():
    torch.manual_seed(0)
    n = 40
    acts = {"blocks.0": torch.zeros(n, 4)}
    acts["blocks.0"][:n // 2] += torch.tensor([2.0, 0.0, 0.0, 0.0])
    acts["blocks.0"][n // 2 :] += torch.tensor([-2.0, 0.0, 0.0, 0.0])
    labels = torch.tensor([0] * (n // 2) + [1] * (n // 2))
    probeset = ProbeSet({"blocks.0": 4}, n_themes=2, steps=300, seed=0)
    probeset.fit(acts, labels)
    records = probeset.measures(acts, labels, epoch=1)
    metrics = {r["metric"] for r in records}
    assert {"perf_theme", "contribution", "eff_rank", "repr_angle"} <= metrics
    perf0 = [
        r for r in records if r["metric"] == "perf_theme" and r["theme"] == "0"
    ][0]
    contrib0 = [
        r for r in records if r["metric"] == "contribution" and r["theme"] == "0"
    ][0]
    assert perf0["value"] >= 0.95
    assert contrib0["value"] >= 0.5


def test_probe_pass_in_run_trajectories(tmp_path):
    """Bout-en-bout : les mesures de sondes arrivent dans le Parquet, avec step et thème."""
    from tests.test_runner import TINY_CFG

    cfg = {**TINY_CFG, "probe": {"enabled": True, "size": 32, "steps": 20}}
    from training_diag.runner.train import run_training
    from training_diag.storage.parquet_store import read_trajectories

    summary = run_training(cfg, tmp_path)
    df = read_trajectories(summary["run_dir"])
    probe_rows = df[df["metric"].isin(["perf_theme", "contribution", "eff_rank", "repr_angle"])]
    assert len(probe_rows) > 0
    assert probe_rows["step"].notna().all()
    assert (probe_rows["cadence"] == -1).all()
    model_rows = probe_rows[probe_rows["layer"] == "model"]
    assert {"perf_theme", "contribution"} <= set(model_rows["metric"])
