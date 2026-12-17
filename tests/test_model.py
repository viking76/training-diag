"""Le mini-ViT de référence : ~1M params, shapes correctes, attention exposée."""

from pathlib import Path

import torch
import yaml

from training_diag.model.vit import MiniViT, ViTConfig

REF_YAML = Path(__file__).parents[1] / "src" / "training_diag" / "model" / "reference.yaml"


def reference_cfg() -> ViTConfig:
    return ViTConfig(**yaml.safe_load(REF_YAML.read_text()))


def tiny_cfg() -> ViTConfig:
    return ViTConfig(img_size=32, patch_size=8, dim=32, depth=2, heads=2, n_classes=5)


def test_reference_param_count():
    """J1 : le modèle figé est bien ~1M params (4-6 couches, Q4)."""
    n = sum(p.numel() for p in MiniViT(reference_cfg()).parameters())
    assert 0.9e6 < n < 1.1e6, f"{n} params"


def test_reference_config_is_frozen():
    assert reference_cfg().depth in (4, 5, 6)
    assert reference_cfg().img_size == 32


def test_forward_shapes_and_attention():
    model = MiniViT(tiny_cfg())
    x = torch.randn(4, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (4, 5)
    assert model.blocks[0].attn.last_attn is not None
    n_patches = (32 // 8) ** 2
    assert model.blocks[0].attn.last_attn.shape == (4, 2, n_patches, n_patches)


def test_attention_rows_sum_to_one():
    model = MiniViT(tiny_cfg())
    model(torch.randn(2, 3, 32, 32))
    rows = model.blocks[0].attn.last_attn.sum(dim=-1)
    assert torch.allclose(rows, torch.ones_like(rows), atol=1e-5)
