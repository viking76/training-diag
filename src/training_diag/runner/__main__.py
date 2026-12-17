"""CLI : python -m training_diag.runner --config configs/reference_run.yaml"""

from __future__ import annotations

import argparse
import json

from training_diag.runner.train import load_config, run_training


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="training-diag runner",
        description="Lance un run instrumenté (P1) : mini-ViT + capteurs D1 + Parquet.",
    )
    parser.add_argument("--config", required=True, help="fichier YAML de configuration du run")
    parser.add_argument("--out-dir", default=None, help="dossier parent des runs (défaut: config)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_dir = args.out_dir or cfg.get("out_dir", "runs")
    summary = run_training(cfg, out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
