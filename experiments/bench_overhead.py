"""Banc d'overhead (J1) : compare des steps instrumentés vs non instrumentés.

Usage : python experiments/bench_overhead.py [--steps 50] [--batch 8]
Le critère v1 est < 5 % sur le run de référence (à mesurer sur la machine cible,
avec la config complète de configs/reference_run.yaml — les rythmes par défaut
n'échantillonnent qu'1 step sur 50).
"""

from __future__ import annotations

import argparse
import time

import torch

from training_diag.model.vit import MiniViT, ViTConfig
from training_diag.sensors.hooks import SensorConfig, SensorHarness


def timed_steps(model, harness, steps, batch, seed):
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    x = torch.randn(batch, 3, 32, 32)
    y = torch.randint(0, 5, (batch,))
    start = time.perf_counter()
    for step in range(steps):
        loss = criterion(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        if harness is not None and harness.sampled(step):
            harness.collect(step, 0, loss.item(), y)
        optimizer.step()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(0)
    cfg = ViTConfig()  # config de référence
    bare = timed_steps(MiniViT(cfg), None, args.steps, args.batch, seed=1)

    torch.manual_seed(0)
    instrumented_model = MiniViT(cfg)
    harness = SensorHarness(instrumented_model, SensorConfig(), n_themes=5)
    full = timed_steps(instrumented_model, harness, args.steps, args.batch, seed=1)

    overhead = (full - bare) / bare * 100
    print(f"steps={args.steps} batch={args.batch}")
    print(f"non instrumenté : {bare:.2f}s")
    print(f"instrumenté (1/50) : {full:.2f}s")
    print(f"overhead : {overhead:+.1f} %  (critère v1 : < 5 %)")


if __name__ == "__main__":
    main()
