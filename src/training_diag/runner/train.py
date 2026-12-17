"""Boucle d'entraînement instrumentée (P1) : modèle + capteurs + Parquet."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from training_diag.model.vit import MiniViT, ViTConfig
from training_diag.probes import ProbeSet, collect_activations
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


def apply_init_noise(model, init_noise: float, seed: int) -> None:
    """Provocation R-001 : dégrade l'initialisation de tous les paramètres.

    Chaque paramètre est multiplié par un facteur (1 - init_noise·u), u ~ U(0,1)
    déterministe (seed+1) : init asymétrique qui favorise les unités mortes.
    Le déclenchement effectif de R-001 se valide en P8 (matrice de provocation).
    """
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for param in model.parameters():
            param.mul_(1 - init_noise * torch.rand_like(param, generator=generator))


def build_synthetic(cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Dataset synthétique déterministe : images bruitées + thèmes (uniformes ou déséquilibrés)."""
    g = torch.Generator().manual_seed(cfg["seed"])
    n = cfg["batch_size"] * cfg["steps_per_epoch"] * max(cfg["epochs"], 1)
    images = torch.randn(n, 3, cfg["model"]["img_size"], cfg["model"]["img_size"], generator=g)
    n_themes = len(cfg["themes"])
    imbalance = (cfg.get("provocation") or {}).get("imbalance")
    if imbalance:
        weights = torch.full((n_themes,), (1 - imbalance) / (n_themes - 1))
        weights[0] = imbalance
        themes = torch.multinomial(weights.expand(n, n_themes), 1, generator=g).squeeze(1)
    else:
        themes = torch.randint(0, n_themes, (n,), generator=g)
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


def probe_pass(
    model,
    probeset: ProbeSet,
    acts: dict[str, torch.Tensor],
    subset_labels,
    epoch: int,
    step: int,
    cfg: dict,
) -> list[dict]:
    """Passe de sonde D2 en fin d'époque : mesures par couche + agrégats « model »."""
    records = probeset.measures(acts, subset_labels, epoch)
    for rec in records:
        rec["step"] = step
        rec["cadence"] = -1  # cadence époque
    agg: dict[tuple[int, str], list[float]] = {}
    for rec in records:
        if rec["metric"] in ("perf_theme", "contribution") and rec["theme"] is not None:
            agg.setdefault((rec["theme"], rec["metric"]), []).append(rec["value"])
    for (theme, metric), values in sorted(agg.items()):
        records.append(
            {
                "layer": "model",
                "metric": metric,
                "theme": theme,
                "value": sum(values) / len(values),
                "epoch": epoch,
                "step": step,
                "cadence": -1,
            }
        )
    return records


def make_probeset(model: MiniViT, n_themes: int, cfg: dict, seed: int) -> ProbeSet:
    """Sondes linéaires sur la sortie de chaque bloc (warm start : refitées chaque époque)."""
    flat_dim = model.cfg.n_patches * model.cfg.dim
    dims = {f"blocks.{i}": flat_dim for i in range(len(model.blocks))}
    return ProbeSet(
        dims,
        n_themes,
        lr=cfg.get("lr", 1e-2),
        steps=cfg.get("steps", 200),
        seed=seed,
    )


def run_training(cfg: dict, out_dir: str | Path = "runs") -> dict:
    """Entraîne le mini-ViT avec capteurs et stockage ; renvoie un résumé."""
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    device = resolve_device(cfg)
    themes: list[str] = cfg["themes"]

    model = MiniViT(ViTConfig(**cfg["model"])).to(device)
    provocation = cfg.get("provocation") or {}
    if provocation.get("init_noise"):
        apply_init_noise(model, float(provocation["init_noise"]), seed)
    sensors = SensorHarness(model, SensorConfig(**cfg.get("sensors", {})), n_themes=len(themes))
    probe_cfg = cfg.get("probe", {})

    if cfg.get("dataset", "synthetic") == "cifar10":
        images, labels = load_cifar10_subset(cfg)
    else:
        images, labels = build_synthetic(cfg)
    images, labels = images.to(device), labels.to(device)

    probeset = None
    if probe_cfg.get("enabled", True):
        n = min(probe_cfg.get("size", 128), len(images))
        subset_images, subset_labels = images[:n], labels[:n]
        probeset = make_probeset(model, len(themes), probe_cfg, seed)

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
            "probe": probe_cfg,
            "provocation": provocation,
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
        if probeset is not None:
            probe_layers = [(f"blocks.{i}", block) for i, block in enumerate(model.blocks)]
            acts = collect_activations(
                model,
                probe_layers,
                subset_images,
                batch_size=probe_cfg.get("batch", 64),
            )
            probeset.fit(acts, subset_labels)
            store.append(
                probe_pass(model, probeset, acts, subset_labels, epoch, global_step, probe_cfg)
            )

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
