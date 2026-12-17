"""Runs de provocation (phase 4) : génère les configs YAML qui déclenchent chaque symptôme.

Usage :
    python experiments/make_provocation_runs.py --out experiments/configs
    python -m training_diag.runner --config experiments/configs/r003-lr-eleve.yaml
Chaque config dérive du run de référence ; le run sain de référence sert de témoin.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

REFERENCE = Path(__file__).parents[1] / "configs" / "reference_run.yaml"

PROVOCATIONS = {
    "r003-lr-eleve": {"lr": 0.01},  # R-003 : lr ×10 sans warmup → explosion
    "r002-saturation": {"lr": 0.005},  # R-002 : lr ×5 → saturation des activations
    "r001-init-degradee": {"init_noise": 1.0},  # R-001 : init dégradée (note v1)
    "r007-desequilibre": {"imbalance": 0.9},  # R-007 : batchs déséquilibrés (note v1)
}


def main() -> None:
    parser = argparse.ArgumentParser(description="génère les configs de runs de provocation")
    parser.add_argument("--out", default="experiments/configs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(REFERENCE.read_text())
    base["dataset"] = "synthetic"

    base_text = yaml.safe_dump(base, allow_unicode=True, sort_keys=False)
    (out / "reference-sain.yaml").write_text(base_text)
    for name, overrides in PROVOCATIONS.items():
        cfg = {**base, "run_id": f"prov-{name}"}
        for key, value in overrides.items():
            if key in ("init_noise", "imbalance"):
                cfg.setdefault("provocation", {})[key] = value
            else:
                cfg[key] = value
        (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    print(f"configs écrites dans {out}")


if __name__ == "__main__":
    main()
