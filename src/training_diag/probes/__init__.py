"""Sondes linéaires par thème (D2) et attribution (D3)."""

from training_diag.probes.gradcam import grad_cam
from training_diag.probes.themes import ProbeSet, collect_activations, eff_rank, repr_angle

__all__ = ["ProbeSet", "collect_activations", "eff_rank", "grad_cam", "repr_angle"]
