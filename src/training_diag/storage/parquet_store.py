"""Stockage d'un run : Parquet format long + events + meta.json (persistance-spec §2)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

TRAJ_COLUMNS = ["step", "epoch", "layer", "metric", "theme", "head", "value", "cadence"]
EVENT_COLUMNS = ["step", "epoch", "kind", "rule_id", "payload"]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunStore:
    """Écriture bufferisée : flush en fichiers de partie, jamais dans la boucle chaude."""

    def __init__(self, run_dir: str | Path, meta: dict | None = None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.meta = {
            "run_id": self.run_dir.name,
            "started_at": _now_iso(),
            "status": "running",
            **(meta or {}),
        }
        self._write_meta()
        self._traj: list[dict] = []
        self._events: list[dict] = []
        self._n_parts = 0

    def _write_meta(self) -> None:
        (self.run_dir / "meta.json").write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2, default=str)
        )

    def append(self, records: list[dict]) -> None:
        for rec in records:
            self._traj.append({key: rec.get(key) for key in TRAJ_COLUMNS})

    def append_event(
        self,
        kind: str,
        step: int | None = None,
        epoch: int | None = None,
        rule_id: str | None = None,
        payload: dict | None = None,
    ) -> None:
        self._events.append(
            {
                "step": step,
                "epoch": epoch,
                "kind": kind,
                "rule_id": rule_id,
                "payload": json.dumps(payload or {}, ensure_ascii=False),
            }
        )

    def flush(self) -> int:
        """Écrit les tampons en fichiers de partie ; renvoie le nombre de lignes traj."""
        written = 0
        if self._traj:
            df = pd.DataFrame(self._traj, columns=TRAJ_COLUMNS)
            path = self.run_dir / "trajectories" / f"part-{self._n_parts:04d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
            written = len(df)
            self._n_parts += 1
            self._traj = []
        if self._events:
            df = pd.DataFrame(self._events, columns=EVENT_COLUMNS)
            path = self.run_dir / "events" / f"part-{self._n_parts:04d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
            self._events = []
        return written

    def close(self, status: str = "done") -> None:
        self.flush()
        self.meta["status"] = status
        self.meta["closed_at"] = _now_iso()
        self._write_meta()


def read_trajectories(run_dir: str | Path) -> pd.DataFrame:
    """Recharge toutes les trajectoires d'un run (fusion des parties)."""
    parts = sorted((Path(run_dir) / "trajectories").glob("part-*.parquet"))
    if not parts:
        return pd.DataFrame(columns=TRAJ_COLUMNS)
    return pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)


def read_events(run_dir: str | Path) -> pd.DataFrame:
    parts = sorted((Path(run_dir) / "events").glob("part-*.parquet"))
    if not parts:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)
