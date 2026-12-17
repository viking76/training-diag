"""Flux D4/D5 : déclaration d'un remède appliqué, vérification avant/après (C2, C5, C7)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from training_diag.kb.confidence import update_confidence

RATIOS = {"improved": 0.9, "aggravation": 1.1}  # sinon stagnation


def mean_loss(run_dir: str | Path, epoch_start: int, epoch_end: int) -> float:
    """Perte moyenne du run entre deux époques (inclusive), depuis le Parquet."""
    from training_diag.storage.parquet_store import read_trajectories

    df = read_trajectories(run_dir)
    sub = df[(df["metric"] == "loss") & (df["epoch"] >= epoch_start) & (df["epoch"] <= epoch_end)]
    if sub.empty:
        raise ValueError(f"aucune mesure de loss entre les époques {epoch_start} et {epoch_end}")
    return float(sub["value"].mean())


def verdict(before: float, after: float) -> str:
    """Compare deux pertes : amélioration si -10 %, aggravation si +10 %, sinon stagnation."""
    if after < before * RATIOS["improved"]:
        return "amelioration"
    if after > before * RATIOS["aggravation"]:
        return "aggravation"
    return "stagnation"


def _predicted_argmax(conn: sqlite3.Connection, remedy_id: str) -> str | None:
    row = conn.execute(
        """SELECT outcome FROM possible_outcomes WHERE remedy_id = ?
           ORDER BY predicted_p DESC LIMIT 1""",
        (remedy_id,),
    ).fetchone()
    return row[0] if row else None


def record_verification(
    conn: sqlite3.Connection,
    run_id: str,
    remedy_id: str,
    before: float,
    after: float,
    before_path: str = "",
    after_path: str = "",
) -> dict:
    """Enregistre l'issue d'un remède et met à jour confiance + distributions (B7/C7).

    L'application du remède doit avoir été déclarée au préalable (table
    `applications`, flux D4 : l'humain applique hors logiciel puis déclare).
    Renvoie le résumé de la vérification.
    """
    app = conn.execute(
        """SELECT app_id FROM applications WHERE remedy_id = ? AND run_id = ?
           ORDER BY app_id DESC LIMIT 1""",
        (remedy_id, run_id),
    ).fetchone()
    if app is None:
        raise ValueError(
            f"aucune application déclarée pour le remède {remedy_id} sur le run {run_id}"
        )
    app_id = app[0]
    outcome = verdict(before, after)
    matched_outcome = _predicted_argmax(conn, remedy_id)
    matched = int(outcome == matched_outcome)
    rule_id = conn.execute(
        "SELECT rule_id FROM remedies WHERE remedy_id = ?", (remedy_id,)
    ).fetchone()[0]

    conn.execute(
        """INSERT INTO verifications (app_id, before_path, after_path, outcome,
           matched_prediction, decided_at) VALUES (?, ?, ?, ?, ?, ?)""",
        (
            app_id,
            before_path,
            after_path,
            outcome,
            matched,
            datetime.now(UTC).isoformat(timespec="seconds"),
        ),
    )
    verif_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.execute(
        """INSERT INTO evidence (rule_id, remedy_id, verif_id, context, effect_size, scope)
           VALUES (?, ?, ?, ?, ?, 'run')""",
        (rule_id, remedy_id, verif_id, run_id, (before - after) / max(before, 1e-12)),
    )
    conn.execute(
        """UPDATE possible_outcomes SET observed_count = observed_count + 1,
           observed_confirmed = observed_confirmed + ? WHERE outcome_id = ?""",
        (matched, f"{remedy_id}-{outcome}"),
    )
    confidence = update_confidence(conn, rule_id, outcome == "amelioration")
    conn.commit()
    return {
        "verif_id": verif_id,
        "rule_id": rule_id,
        "remedy_id": remedy_id,
        "outcome": outcome,
        "matched_prediction": bool(matched),
        "confidence": confidence,
    }


def record_application(
    conn: sqlite3.Connection,
    run_id: str,
    remedy_id: str,
    signal_id: int | None = None,
    applied_by: str = "humain",
    params: str = "",
) -> int:
    """Déclaration manuelle (D4) : le remède a été appliqué hors logiciel."""
    conn.execute(
        """INSERT INTO applications (run_id, signal_id, remedy_id, applied_at, applied_by, params)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            run_id,
            signal_id,
            remedy_id,
            datetime.now(UTC).isoformat(timespec="seconds"),
            applied_by,
            params,
        ),
    )
    conn.commit()
    return int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
