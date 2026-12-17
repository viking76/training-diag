"""Stockage Parquet : roundtrip, parties multiples, meta.json (persistance-spec §2)."""

from training_diag.storage.parquet_store import (
    TRAJ_COLUMNS,
    RunStore,
    read_events,
    read_trajectories,
)


def make_records(step, epoch, n=3):
    return [
        {
            "step": step,
            "epoch": epoch,
            "layer": f"blocks.{i}",
            "metric": "act_norm",
            "theme": None,
            "head": None,
            "value": float(i) + step,
            "cadence": 50,
        }
        for i in range(n)
    ]


def test_roundtrip(tmp_path):
    store = RunStore(tmp_path / "run-a", meta={"seed": 0})
    store.append(make_records(0, 0))
    store.flush()
    df = read_trajectories(tmp_path / "run-a")
    assert len(df) == 3
    assert list(df.columns) == TRAJ_COLUMNS
    assert df["value"].tolist() == [0.0, 1.0, 2.0]


def test_multiple_flushes_concatenate(tmp_path):
    store = RunStore(tmp_path / "run-b")
    store.append(make_records(0, 0))
    store.flush()
    store.append(make_records(50, 1))
    store.flush()
    df = read_trajectories(tmp_path / "run-b")
    assert len(df) == 6
    assert df["step"].nunique() == 2
    assert (tmp_path / "run-b" / "trajectories").glob("part-*.parquet")


def test_meta_and_status(tmp_path):
    store = RunStore(tmp_path / "run-c", meta={"seed": 3, "themes": ["a", "b"]})
    assert (tmp_path / "run-c" / "meta.json").exists()
    store.close()
    import json

    meta = json.loads((tmp_path / "run-c" / "meta.json").read_text())
    assert meta["status"] == "done"
    assert meta["run_id"] == "run-c"
    assert meta["seed"] == 3


def test_events_roundtrip(tmp_path):
    store = RunStore(tmp_path / "run-d")
    store.append_event("epoch_summary", epoch=0, payload={"avg_loss": 1.5})
    store.flush()
    events = read_events(tmp_path / "run-d")
    assert events.iloc[0]["kind"] == "epoch_summary"
    assert '"avg_loss": 1.5' in events.iloc[0]["payload"]


def test_empty_read(tmp_path):
    df = read_trajectories(tmp_path / "does-not-exist")
    assert len(df) == 0
    assert list(df.columns) == TRAJ_COLUMNS
