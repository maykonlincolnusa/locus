"""Unit tests for DirtyReplay determinism, dirt coverage, and round-trips."""

from __future__ import annotations

from pathlib import Path

from locus.data_pipeline.dirty_replay import DirtClass, DirtyReplay, DirtyReplayConfig

FORBIDDEN_PII_KEYS = {"caller_id", "phone", "name", "email", "device_id", "address", "cpf"}


def test_dirty_replay_reproducibility_and_dirt_coverage() -> None:
    cfg = DirtyReplayConfig(seed=123, n_events=2_500)
    b1 = DirtyReplay(cfg).generate_bundle()
    b2 = DirtyReplay(cfg).generate_bundle()

    assert b1.events == b2.events
    assert b1.manifest == b2.manifest
    assert len(b1.events) == 2_500

    seen_dirt = {
        meta["dirt_class"] for meta in b1.manifest.values() if meta["dirt_class"] is not None
    }
    assert seen_dirt == {dc.value for dc in DirtClass}

    for ev in b1.events:
        assert not (set(ev) & FORBIDDEN_PII_KEYS)


def test_dirty_replay_json_and_csv_roundtrip(tmp_path: Path) -> None:
    cfg = DirtyReplayConfig(seed=42, n_events=300, out_path=tmp_path)
    replay = DirtyReplay(cfg)
    bundle = replay.generate_bundle()

    json_path = replay.to_json(bundle.events, tmp_path / "sample.ndjson")
    csv_path = replay.to_csv(bundle.events, tmp_path / "sample.csv")

    from_json = replay.read(json_path)
    from_csv = replay.read(csv_path)

    assert len(from_json) == len(bundle.events)
    assert len(from_csv) == len(bundle.events)
    assert [r["event_id"] for r in from_json] == [r["event_id"] for r in from_csv]
    assert [r["signal_type"] for r in from_json] == [r["signal_type"] for r in from_csv]
