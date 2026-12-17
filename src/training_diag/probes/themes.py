"""Sondes linéaires par thème et mesures dérivées (D2, pré-spec F3).

Définitions v1 (documentées, à affiner en v1.x) :
- `perf_theme(t, k)` : précision de la sonde de la couche k sur les exemples du thème t ;
- `contribution(t, k)` : probabilité moyenne assignée au thème t par la sonde sur
  les exemples du thème t (la couche « connaît » le thème) ;
- `eff_rank(k)` (capacité_utilisée) : rang effectif des activations (entropie des
  valeurs singulières) — plafond de capacité de la couche ;
- `repr_angle(t1, t2, k)` : angle (degrés) entre les centroïdes d'activation des
  deux thèmes — leur rapprochement annonce un conflit (R-009).
Les sondes sont entraînées sur un sous-ensemble gelé à chaque fin d'époque :
la précision mesurée sur ce sous-ensemble est un proxy assumé en v1.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def collect_activations(model, layers, images, batch_size=64, device="cpu"):
    """Fait passer `images` dans le modèle gelé et renvoie {couche: (N, F)}."""
    acts: dict[str, list[torch.Tensor]] = {name: [] for name, _ in layers}
    handles = []

    def make_hook(name):
        def hook(_m, _i, out):
            acts[name].append(out.detach().reshape(out.shape[0], -1).cpu())

        return hook

    for name, module in layers:
        handles.append(module.register_forward_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            model(images[i : i + batch_size].to(device))
    for handle in handles:
        handle.remove()
    if was_training:
        model.train()
    return {name: torch.cat(tensors) for name, tensors in acts.items()}


def eff_rank(activation: torch.Tensor) -> float:
    """Rang effectif : exp(entropie des valeurs singulières normalisées)."""
    centered = activation - activation.mean(dim=0)
    singular = torch.linalg.svdvals(centered)
    probs = (singular / singular.sum().clamp_min(1e-12)).clamp_min(0)
    probs = probs[probs > 0]
    return float(torch.exp(-(probs * probs.log()).sum()))


def repr_angle(activation: torch.Tensor, labels: torch.Tensor, t1: int, t2: int) -> float:
    """Angle en degrés entre les centroïdes d'activation des thèmes t1 et t2."""
    c1 = activation[labels == t1].mean(dim=0)
    c2 = activation[labels == t2].mean(dim=0)
    cos = torch.dot(c1, c2) / (c1.norm() * c2.norm()).clamp_min(1e-12)
    return float(torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0))))


class ProbeSet:
    """Une sonde linéaire par couche, entraînée conjointement sur activations gelées."""

    def __init__(self, layer_dims: dict[str, int], n_themes: int, lr=1e-2, steps=300, seed=0):
        torch.manual_seed(seed)
        self.layer_dims = dict(layer_dims)
        self.n_themes = n_themes
        self.steps = steps
        self.probes = {name: nn.Linear(dim, n_themes) for name, dim in layer_dims.items()}
        self.optimizer = torch.optim.Adam(
            [p for probe in self.probes.values() for p in probe.parameters()], lr=lr
        )

    def fit(self, acts: dict[str, torch.Tensor], labels: torch.Tensor) -> float:
        """Entraîne toutes les sondes ; renvoie la perte finale moyenne."""
        final = 0.0
        for _ in range(self.steps):
            self.optimizer.zero_grad()
            losses = [
                nn.functional.cross_entropy(probe(acts[name]), labels)
                for name, probe in self.probes.items()
            ]
            loss = torch.stack(losses).sum()
            loss.backward()
            self.optimizer.step()
            final = float(loss.detach()) / len(self.probes)
        return final

    @torch.no_grad()
    def measures(
        self, acts: dict[str, torch.Tensor], labels: torch.Tensor, epoch: int
    ) -> list[dict]:
        records: list[dict] = []

        def rec(layer, metric, value, theme=None):
            records.append(
                {
                    "layer": layer,
                    "metric": metric,
                    "theme": theme,
                    "value": float(value),
                    "epoch": epoch,
                }
            )

        for name, probe in self.probes.items():
            act, probs = acts[name], probe(acts[name]).softmax(dim=-1)
            pred = probs.argmax(dim=-1)
            for theme in range(self.n_themes):
                mask = labels == theme
                if not mask.any():
                    continue
                rec(name, "perf_theme", (pred[mask] == theme).float().mean(), theme=str(theme))
                rec(name, "contribution", probs[mask, theme].mean(), theme=str(theme))
            rec(name, "eff_rank", eff_rank(act))
            for t1 in range(self.n_themes):
                for t2 in range(t1 + 1, self.n_themes):
                    if (labels == t1).any() and (labels == t2).any():
                        rec(
                            name,
                            "repr_angle",
                            repr_angle(act, labels, t1, t2),
                            theme=f"{t1}/{t2}",
                        )
        return records
