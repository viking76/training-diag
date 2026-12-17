"""CLI post-mortem (J3) : python -m training_diag.kb <commande> …"""

from __future__ import annotations

import argparse
import json

from training_diag.engine.rules_engine import evaluate_run
from training_diag.kb.importer import import_rules, register_run
from training_diag.kb.schema import connect


def _default_db() -> str:
    return "kb/knowledge.sqlite"


def cmd_import_rules(args) -> None:
    conn = connect(args.db)
    ids = import_rules(conn, args.rules)
    print(json.dumps({"imported": ids}, ensure_ascii=False))


def cmd_register_run(args) -> None:
    conn = connect(args.db)
    run_id = register_run(conn, args.run)
    print(json.dumps({"run_id": run_id}, ensure_ascii=False))


RULE_COLUMNS = ("rule_id", "nom", "confiance", "n_verified", "portée")
SIGNAL_COLUMNS = ("run_id", "rule_id", "step_detected", "step_onset_est", "severity")


def _rows_as_dicts(rows, columns):
    return [dict(zip(columns, row, strict=True)) for row in rows]


def cmd_rules(args) -> None:
    conn = connect(args.db)
    rows = conn.execute(
        "SELECT rule_id, name, confidence, n_verified, portée FROM rules ORDER BY rule_id"
    ).fetchall()
    print(json.dumps(_rows_as_dicts(rows, RULE_COLUMNS), ensure_ascii=False, indent=2))


def cmd_signals(args) -> None:
    conn = connect(args.db)
    query = (
        "SELECT s.run_id, s.rule_id, s.step_detected, s.step_onset_est, s.severity "
        "FROM signals s JOIN runs r ON r.run_id = s.run_id"
    )
    params: tuple = ()
    if args.run:
        query += " WHERE s.run_id = ?"
        params = (args.run,)
    rows = conn.execute(query + " ORDER BY s.run_id, s.rule_id", params).fetchall()
    print(json.dumps(_rows_as_dicts(rows, SIGNAL_COLUMNS), ensure_ascii=False, indent=2))


def cmd_evaluate(args) -> None:
    """Évalue les règles sur un run enregistré et écrit les signaux en base (B1)."""
    conn = connect(args.db)
    run_id = register_run(conn, args.run)
    for signal in evaluate_run(args.rules, args.run):
        conn.execute(
            """INSERT INTO signals (run_id, rule_id, step_detected, step_onset_est, severity, paths)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                signal["rule_id"],
                signal["step_detected"],
                signal["step_onset_est"],
                signal["severity"],
                signal["layer"],
            ),
        )
    conn.commit()
    count = conn.execute("SELECT COUNT(*) FROM signals WHERE run_id = ?", (run_id,)).fetchone()[0]
    print(json.dumps({"run_id": run_id, "signals": count}, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="training-diag kb", description="Base de connaissances : règles, runs, signaux."
    )
    parser.add_argument(
        "--db", default=_default_db(), help="chemin SQLite (défaut: kb/knowledge.sqlite)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("import-rules", help="importe (ou met à jour) rules/*.yaml")
    p.add_argument("--rules", default="rules")
    p.set_defaults(fn=cmd_import_rules)

    p = sub.add_parser("register-run", help="enregistre un run depuis son meta.json")
    p.add_argument("--run", required=True)
    p.set_defaults(fn=cmd_register_run)

    p = sub.add_parser("rules", help="liste les règles et leur confiance")
    p.set_defaults(fn=cmd_rules)

    p = sub.add_parser("signals", help="signaux enregistrés (tous runs ou un run)")
    p.add_argument("--run", default=None)
    p.set_defaults(fn=cmd_signals)

    p = sub.add_parser("evaluate", help="évalue les règles sur un run et stocke les signaux")
    p.add_argument("--rules", default="rules")
    p.add_argument("--run", required=True)
    p.set_defaults(fn=cmd_evaluate)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
