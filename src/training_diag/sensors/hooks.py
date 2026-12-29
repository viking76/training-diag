"""Capteurs D1 : hooks échantillonnés sur les couches du modèle (cf. pre-spec D1)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

Record = dict[str, object]


@dataclass
class SensorConfig:
    """Rythmes d'échantillonnage (pre-spec §2) et bornes de mesure."""

    sample_every_step: int = 50  # rythme 1 : 1 step sur N
    interval_steps: int = 500  # rythme 2 : toutes les N steps
    saturation_bound: float = 6.0  # |activation| au-delà de laquelle on compte saturée
    dead_eps: float = 1e-8  # moyenne d'activation sous laquelle une unité est morte


def gini_coefficient(p: torch.Tensor) -> torch.Tensor:
    """Gini par distribution sur la dernière dimension (probas sommant à ~1)."""
    n = p.shape[-1]
    sorted_p, _ = p.sort(dim=-1)
    total = sorted_p.sum(dim=-1).clamp_min(1e-12)
    cum = sorted_p.cumsum(dim=-1)
    return (n + 1 - 2 * (cum / total.unsqueeze(-1)).sum(dim=-1)) / n


class SensorHarness:
    """Attache des forward hooks sur les couches, échantillonne et produit des enregistrements.

    Usage dans la boucle d'entraînement :
        loss.backward()
        if harness.sampled(step):
            records = harness.collect(step, epoch, loss, targets)
        optimizer.step()
    Les enregistrements suivent le format long de `persistance-spec.md` §2.1.
    """

    def __init__(self, model: nn.Module, cfg: SensorConfig | None = None, n_themes: int = 1):
        self.cfg = cfg or SensorConfig()
        self.model = model
        self.n_themes = n_themes
        self._acts: dict[str, torch.Tensor] = {}
        layers = model.layer_modules()
        self.layer_names = [name for name, _ in layers]
        self._handles = [m.register_forward_hook(self._make_hook(name)) for name, m in layers]
        self._param_groups = [(name, list(m.parameters())) for name, m in layers]
        self.attn_modules: list[tuple[str, nn.Module]] = []
        for i, block in enumerate(getattr(model, "blocks", [])):
            if hasattr(block, "attn"):
                self.attn_modules.append((f"blocks.{i}.attn", block.attn))
        self._prev_snap: dict[str, list[torch.Tensor]] | None = None

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            self._acts[name] = output.detach()

        return hook

    def sampled(self, step: int) -> int | None:
        """Cadence si le step est échantillonné, sinon None (rythmes pre-spec §2)."""
        if step % self.cfg.interval_steps == 0:
            return self.cfg.interval_steps
        if step % self.cfg.sample_every_step == 0:
            return self.cfg.sample_every_step
        return None

    def collect(
        self, step: int, epoch: int, loss: float, targets: torch.Tensor
    ) -> list[Record]:
        """Mesure activations, attention, gradients et poids au step courant.

        À appeler après `loss.backward()` et avant `optimizer.step()`, uniquement
        si `sampled(step)` est vrai. Vide le tampon d'activations.
        """
        cadence = self.sampled(step)
        if cadence is None:
            return []
        recs: list[Record] = []

        def rec(layer, metric, value, theme=None, head=None):
            scalar = value.detach() if torch.is_tensor(value) else value
            recs.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "layer": layer,
                    "metric": metric,
                    "theme": theme,
                    "head": head,
                    "value": float(scalar),
                    "cadence": cadence,
                }
            )

        for name in self.layer_names:
            act = self._acts.pop(name, None)
            if act is None:
                continue
            flat = act.reshape(act.shape[0], -1)
            unit_mean = flat.abs().mean(dim=0)
            rec(name, "act_norm", torch.linalg.vector_norm(act))
            rec(name, "frac_dead", (unit_mean < self.cfg.dead_eps).float().mean())
            rec(name, "quantile_p99", act.flatten().float().quantile(0.99))
            rec(
                name,
                "frac_saturated",
                (act.abs() > self.cfg.saturation_bound).float().mean(),
            )

        eps = 1e-9
        for name, attn in self.attn_modules:
            p = attn.last_attn
            if p is None:
                continue
            entropy = -(p * (p + eps).log()).sum(dim=-1)  # (B, H, N)
            gini = gini_coefficient(p)  # (B, H, N)
            for head in range(p.shape[1]):
                rec(name, "attn_entropy", entropy[:, head].mean(), head=head)
                rec(name, "attn_gini", gini[:, head].mean(), head=head)

        for name, params in self._param_groups:
            sq = torch.tensor(0.0)
            for p in params:
                if p.grad is not None:
                    sq = sq + p.grad.pow(2).sum()
            rec(name, "grad_norm", sq.sqrt())

        snap = {name: [p.detach().clone() for p in ps] for name, ps in self._param_groups}
        if self._prev_snap is not None:
            for name, params in self._param_groups:
                sq = torch.tensor(0.0)
                for p, prev in zip(params, self._prev_snap[name], strict=True):
                    sq = sq + (p - prev).pow(2).sum()
                rec(name, "delta_weights", sq.sqrt())
        self._prev_snap = snap

        rec("model", "loss", loss)
        counts = torch.bincount(targets, minlength=self.n_themes)
        for theme_idx, count in enumerate(counts.tolist()):
            rec("model", "freq_theme", count / max(len(targets), 1), theme=str(theme_idx))

        return recs
