"""Import des règles YAML (source maîtresse, Q1) et des runs dans SQLite."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def import_rules(conn, rules_dir: str | Path) -> list[str]:
    """Importe (ou met à jour) les règles et leurs remèdes ; renvoie les ids."""
    imported = []
    for path in sorted(Path(rules_dir).glob("*.yaml")):
        rule = yaml.safe_load(path.read_text())
        rule_id = rule["id"]
        conn.execute(
            """INSERT INTO rules (rule_id, name, yaml_path, yaml_hash, contexts,
               confidence, created_at, updated_at, portée)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(rule_id) DO UPDATE SET
                 name=excluded.name, yaml_path=excluded.yaml_path,
                 yaml_hash=excluded.yaml_hash, contexts=excluded.contexts,
                 updated_at=excluded.updated_at, portée=excluded.portée,
                 confidence=CASE WHEN rules.n_verified = 0
                            THEN excluded.confidence ELSE rules.confidence END""",
            (
                rule_id,
                rule["nom"],
                str(path),
                hashlib.sha256(path.read_bytes()).hexdigest(),
                json.dumps(rule.get("contexte", {}), ensure_ascii=False),
                rule["confiance_initiale"],
                _now(),
                _now(),
                rule.get("portee"),
            ),
        )
        conn.execute(
            "DELETE FROM possible_outcomes WHERE remedy_id LIKE ? || '-rem%'", (rule_id,)
        )
        conn.execute("DELETE FROM remedies WHERE rule_id = ?", (rule_id,))
        for i, remedy in enumerate(rule.get("remedes", [])):
            remedy_id = f"{rule_id}-rem{i}"
            conn.execute(
                "INSERT INTO remedies (remedy_id, rule_id, action, note) VALUES (?, ?, ?, ?)",
                (remedy_id, rule_id, remedy["action"], None),
            )
            for outcome, prob in remedy.get("resultats_possibles", {}).items():
                conn.execute(
                    """INSERT INTO possible_outcomes
                       (outcome_id, remedy_id, outcome, predicted_p) VALUES (?, ?, ?, ?)""",
                    (f"{remedy_id}-{outcome}", remedy_id, outcome, prob),
                )
        imported.append(rule_id)
    conn.commit()
    return imported


def register_run(conn, run_dir: str | Path) -> str:
    """Enregistre un run depuis son meta.json + insère les thèmes (source manual)."""
    meta = json.loads((Path(run_dir) / "meta.json").read_text())
    run_id = meta["run_id"]
    model = meta.get("model", {})
    conn.execute(
        """INSERT INTO runs (run_id, started_at, model_family, n_layers, n_params,
           dataset, themes, hyperparams, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(run_id) DO UPDATE SET status=excluded.status""",
        (
            run_id,
            meta.get("started_at"),
            "mini-vit",
            model.get("depth"),
            None,
            meta.get("dataset"),
            json.dumps(meta.get("themes", []), ensure_ascii=False),
            json.dumps(meta.get("hyperparams", {}), ensure_ascii=False),
            meta.get("status", "done"),
        ),
    )
    for theme in meta.get("themes", []):
        conn.execute(
            """INSERT INTO themes (name, modality, source) VALUES (?, 'image', 'manual')
               ON CONFLICT(name) DO NOTHING""",
            (theme,),
        )
    conn.commit()
    return run_id


def load_rules(rules_dir: str | Path) -> list[dict]:
    return [yaml.safe_load(p.read_text()) for p in sorted(Path(rules_dir).glob("*.yaml"))]
