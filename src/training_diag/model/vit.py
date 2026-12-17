"""Mini-ViT de référence (config figée, cf. plan P1) et variantes réduites pour les tests."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ViTConfig:
    """Configuration du mini-ViT. La référence (reference.yaml) est figée pour la v1."""

    img_size: int = 32
    patch_size: int = 8
    dim: int = 128
    depth: int = 6
    heads: int = 4
    mlp_ratio: int = 3
    n_classes: int = 5
    dropout: float = 0.0

    @property
    def n_patches(self) -> int:
        return (self.img_size // self.patch_size) ** 2


class MultiHeadSelfAttention(nn.Module):
    """Attention multi-têtes qui expose ses probabilités pour les capteurs."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.last_attn: torch.Tensor | None = None  # (B, H, N, N), détachée

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        self.last_attn = attn.detach()
        out = (attn @ v).transpose(1, 2).reshape(b, n, self.heads * self.head_dim)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        hidden = cfg.dim * cfg.mlp_ratio
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.attn = MultiHeadSelfAttention(cfg.dim, cfg.heads)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, cfg.dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MiniViT(nn.Module):
    """ViT minimal : patch embedding + blocks + moyenne des patches + tête linéaire."""

    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(
            3, cfg.dim, kernel_size=cfg.patch_size, stride=cfg.patch_size
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.n_patches, cfg.dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))

    def layer_modules(self) -> list[tuple[str, nn.Module]]:
        """Modules instrumentés par les capteurs, dans l'ordre (fiche A6)."""
        layers = [("patch_embed", self.patch_embed)]
        layers += [(f"blocks.{i}", block) for i, block in enumerate(self.blocks)]
        layers.append(("head", self.head))
        return layers
