"""Boucle d'entraînement instrumentée (P1) : modèle + capteurs + Parquet."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from training_diag.model.vit import MiniViT, ViTConfig
from training_diag.sensors.hooks import SensorConfig, SensorHarness
from training_diag.storage.parquet_store import RunStore

DEFAULT_THEME_CLASSES = {
    "avion": [0],  # airplane
    "oiseau": [2],  # bird
    "chat": [3],  # cat
    "cheval": [7],  # horse
    "navire": [8],  # ship
}


def resolve_device(cfg: dict) -> str:
    wanted = cfg.get("device", "auto")
    if wanted == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return wanted


def build_synthetic(cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Dataset synthétique déterministe : images bruitées + thèmes uniformes."""
    g = torch.Generator().manual_seed(cfg["seed"])
    n = cfg["batch_size"] * cfg["steps_per_epoch"] * max(cfg["epochs"], 1)
    images = torch.randn(n, 3, cfg["model"]["img_size"], cfg["model"]["img_size"], generator=g)
    themes = torch.randint(0, len(cfg["themes"]), (n,), generator=g)
    return images, themes


def load_cifar10_subset(cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Sous-ensemble CIFAR-10 réduit aux thèmes suivis (télécharge dans .data/)."""
    from torchvision.datasets import CIFAR10

    theme_classes = cfg.get("theme_classes", DEFAULT_THEME_CLASSES)
    ds = CIFAR10(root=".data", train=True, download=True)
    class_to_theme = {c: i for i, (_, classes) in enumerate(theme_classes.items()) for c in classes}
    keep = [i for i, label in enumerate(ds.targets) if label in class_to_theme]
    per_theme = cfg["batch_size"] * cfg["steps_per_epoch"] * cfg["epochs"] // len(theme_classes)
    by_theme: dict[int, list[int]] = {}
    for i in keep:
        by_theme.setdefault(class_to_theme[ds.targets[i]], []).append(i)
    images, themes = [], []
    for theme_idx, indices in by_theme.items():
        take = indices[:per_theme]
        images.append(torch.stack([ds[i][0] for i in take]))  # type: ignore[arg-type]
        themes.append(torch.full((len(take),), theme_idx, dtype=torch.long))
    return torch.cat(images), torch.cat(themes)


def run_training(cfg: dict, out_dir: str | Path = "runs") -> dict:
    """Entraîne le mini-ViT avec capteurs et stockage ; renvoie un résumé."""
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    device = resolve_device(cfg)
    themes: list[str] = cfg["themes"]

    model = MiniViT(ViTConfig(**cfg["model"])).to(device)
    sensors = SensorHarness(model, SensorConfig(**cfg.get("sensors", {})), n_themes=len(themes))

    if cfg.get("dataset", "synthetic") == "cifar10":
        images, labels = load_cifar10_subset(cfg)
    else:
        images, labels = build_synthetic(cfg)
    images, labels = images.to(device), labels.to(device)

    run_id = cfg.get("run_id") or f"run-{time.strftime('%Y%m%d-%H%M%S')}-s{seed}"
    run_dir = Path(out_dir) / run_id
    store = RunStore(
        run_dir,
        meta={
            "model": asdict(model.cfg),
            "dataset": cfg.get("dataset", "synthetic"),
            "themes": themes,
            "hyperparams": {
                "epochs": cfg["epochs"],
                "steps_per_epoch": cfg["steps_per_epoch"],
                "batch_size": cfg["batch_size"],
                "lr": cfg["lr"],
                "optimizer": "adamw",
            },
            "seed": seed,
            "device": device,
            "sensors": asdict(sensors.cfg),
        },
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    n = len(images)
    losses: list[float] = []
    global_step = 0

    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=generator)
        for i in range(cfg["steps_per_epoch"]):
            start = (i * cfg["batch_size"]) % n
            idx = perm[start : start + cfg["batch_size"]]
            if len(idx) < cfg["batch_size"]:  # wrap-around en fin de perm
                idx = torch.cat([idx, perm[: cfg["batch_size"] - len(idx)]])
            optimizer.zero_grad()
            loss = criterion(model(images[idx]), labels[idx])
            loss.backward()
            if sensors.sampled(global_step) is not None:
                store.append(sensors.collect(global_step, epoch, loss.item(), labels))
            optimizer.step()
            losses.append(loss.item())
            global_step += 1
        avg = sum(losses[-cfg["steps_per_epoch"] :]) / cfg["steps_per_epoch"]
        store.append_event("epoch_summary", epoch=epoch, payload={"avg_loss": avg})

    store.flush()
    store.close()
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "device": device,
        "steps": global_step,
        "losses": losses,
    }


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())
