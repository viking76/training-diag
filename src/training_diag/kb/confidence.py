"""Mise à jour de confiance des règles après vérification (B7, persistance-spec §3)."""

from __future__ import annotations

import sqlite3


def update_confidence(conn: sqlite3.Connection, rule_id: str, confirmed: bool) -> float:
    """Moyenne glissante : la confiance converge vers le taux de vérifications confirmées.

    La `confiance_initiale` du YAML sert de prior ; chaque vérification confirmée
    (remède suivi d'une amélioration) la tire vers 1.0, chaque échec vers 0.0.
    Renvoie la nouvelle confiance.
    """
    row = conn.execute(
        "SELECT confidence, n_verified FROM rules WHERE rule_id = ?", (rule_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"règle inconnue : {rule_id}")
    confidence, n = float(row[0]), int(row[1])
    new_confidence = (confidence * n + (1.0 if confirmed else 0.0)) / (n + 1)
    conn.execute(
        "UPDATE rules SET confidence = ?, n_verified = ?,"
        " updated_at = datetime('now') WHERE rule_id = ?",
        (new_confidence, n + 1, rule_id),
    )
    conn.commit()
    return new_confidence
