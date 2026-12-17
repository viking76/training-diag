"""Attribution D3 : Grad-CAM par couche (wrapper Captum), matière première de la vue A3."""

from __future__ import annotations

import torch


def grad_cam(model, layer, image: torch.Tensor, target_class: int) -> torch.Tensor:
    """Carte Grad-CAM (grille de patches) pour une image et une classe cible.

    `layer` est le module torch à sonder (ex. `model.blocks[-1]`).
    Renvoie un tenseur (h, w) détaché, h = w = img_size / patch_size.
    """
    from captum.attr import LayerGradCam

    cam = LayerGradCam(model, layer)
    attribution = cam.attribute(image.unsqueeze(0), target=target_class)
    return attribution[0, 0].detach().cpu()
