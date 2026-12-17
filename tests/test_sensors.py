"""Capteurs D1 : rythmes d'échantillonnage et mesures de base sur un mini modèle."""

import torch

from training_diag.model.vit import MiniViT, ViTConfig
from training_diag.sensors.hooks import SensorConfig, SensorHarness


def tiny_setup(sample_every_step=1, interval_steps=500):
    torch.manual_seed(0)
    model = MiniViT(ViTConfig(img_size=32, patch_size=8, dim=32, depth=2, heads=2, n_classes=5))
    harness = SensorHarness(model, SensorConfig(sample_every_step, interval_steps), n_themes=5)
    return model, harness


def test_sampling_rhythms():
    harness = SensorHarness(
        MiniViT(ViTConfig(dim=32, depth=1, heads=2)),
        SensorConfig(sample_every_step=50, interval_steps=500),
    )
    assert harness.sampled(0) == 500  # les deux rythmes → interval prioritaire
    assert harness.sampled(50) == 50
    assert harness.sampled(500) == 500
    assert harness.sampled(51) is None
    assert harness.sampled(499) is None


def test_collect_returns_all_base_measures():
    model, harness = tiny_setup()
    images = torch.randn(8, 3, 32, 32)
    targets = torch.randint(0, 5, (8,))
    loss = torch.nn.functional.cross_entropy(model(images), targets)
    loss.backward()
    records = harness.collect(0, 0, loss.item(), targets)
    loss = torch.nn.functional.cross_entropy(model(images), targets)  # nouveau forward
    loss.backward()
    records += harness.collect(50, 0, loss.item(), targets)  # 2e collect → delta_weights

    metrics = {r["metric"] for r in records}
    expected = {
        "act_norm",
        "frac_dead",
        "quantile_p99",
        "frac_saturated",
        "attn_entropy",
        "attn_gini",
        "grad_norm",
        "delta_weights",
        "loss",
        "freq_theme",
    }
    assert expected <= metrics, f"manque: {expected - metrics}"


def test_records_have_long_format_fields():
    model, harness = tiny_setup()
    targets = torch.randint(0, 5, (8,))
    loss = torch.nn.functional.cross_entropy(model(torch.randn(8, 3, 32, 32)), targets)
    loss.backward()
    for record in harness.collect(0, 0, loss.item(), targets):
        assert set(record) == {
            "step", "epoch", "layer", "metric", "theme", "head", "value", "cadence"
        }
        assert isinstance(record["value"], float)


def test_attention_measures_per_head():
    model, harness = tiny_setup()
    targets = torch.randint(0, 5, (8,))
    loss = torch.nn.functional.cross_entropy(model(torch.randn(8, 3, 32, 32)), targets)
    loss.backward()
    records = harness.collect(0, 0, loss.item(), targets)
    heads = {r["head"] for r in records if r["metric"] == "attn_entropy"}
    assert heads == {0, 1}  # 2 têtes → 2 enregistrements par couche d'attention


def test_freq_theme_sums_to_one():
    model, harness = tiny_setup()
    targets = torch.tensor([0, 0, 1, 2, 3, 4, 4, 4])
    loss = torch.nn.functional.cross_entropy(model(torch.randn(8, 3, 32, 32)), targets)
    loss.backward()
    records = harness.collect(0, 0, loss.item(), targets)
    total = sum(r["value"] for r in records if r["metric"] == "freq_theme")
    assert abs(total - 1.0) < 1e-6


def test_unsampled_steps_collect_nothing():
    model, harness = tiny_setup(sample_every_step=50, interval_steps=500)
    assert harness.sampled(1) is None
    targets = torch.randint(0, 5, (8,))
    loss = torch.nn.functional.cross_entropy(model(torch.randn(8, 3, 32, 32)), targets)
    loss.backward()
    assert harness.collect(1, 0, loss.item(), targets) == []
