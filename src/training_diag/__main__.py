"""CLI unifiée : python -m training_diag <run|kb|dashboard|folding> …"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def streamlit_command(run_dir: str, rules: str) -> list[str]:
    """Commande streamlit exacte pour le dashboard (pure, testable)."""
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        str(run_dir),
        "--",
        "--rules",
        rules,
    ]


def cmd_run(args) -> None:
    from training_diag.runner.train import load_config, run_training

    cfg = load_config(args.config)
    out_dir = args.out_dir or cfg.get("out_dir", "runs")
    summary = run_training(cfg, out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_dashboard(args) -> None:
    import subprocess

    subprocess.run(streamlit_command(args.run_dir, args.rules), check=False)


def cmd_folding(args) -> None:
    from training_diag.folding import generate_from_dir

    conn = connect_if_exists(args.db) if args.db else None
    tree = generate_from_dir(args.rules, args.out, conn)
    if conn is not None:
        conn.close()
    print(f"folding écrit dans {args.out} ({count_leaves(tree)} feuilles)")


def connect_if_exists(db: str):
    from training_diag.kb.schema import connect

    return connect(db)


def count_leaves(tree: dict) -> int:
    if tree["type"] == "leaf":
        return len(tree.get("rules", []))
    return count_leaves(tree["yes"]) + count_leaves(tree["no"])


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)

    if argv and argv[0] == "kb":
        from training_diag.kb.__main__ import main as kb_main

        kb_main(argv[1:])
        return

    parser = argparse.ArgumentParser(
        prog="training-diag",
        description="Observatoire de diagnostic pendant l'entraînement.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="lance un run instrumenté (P1/P2)")
    p.add_argument("--config", required=True, help="fichier YAML de configuration")
    p.add_argument("--out-dir", default=None, help="dossier parent des runs")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("dashboard", help="ouvre le dashboard Streamlit (P6)")
    p.add_argument("run_dir", nargs="?", default="runs", help="dossier des runs")
    p.add_argument("--rules", default="rules", help="dossier des règles YAML")
    p.set_defaults(fn=cmd_dashboard)

    p = sub.add_parser("folding", help="génère l'arbre de diagnostic dérivé (P7)")
    p.add_argument("--rules", default="rules")
    p.add_argument("--out", default="folding.json")
    p.add_argument("--db", default=None, help="base SQLite pour versionner l'artefact")
    p.set_defaults(fn=cmd_folding)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
