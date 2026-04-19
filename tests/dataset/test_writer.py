"""Unit tests for dataset.writer — write_jsonl."""

from __future__ import annotations

from pathlib import Path

import orjson
import pytest

from dance_dataset_builder.dataset.writer import write_jsonl
from dance_dataset_builder.domain.models import DatasetRecord

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_record(
    segment_id: str = "vid0001_seg0000",
    video_id: str = "vid0001",
    time_start: float = 0.0,
    time_end: float = 4.0,
    bpm: float = 120.0,
    mel_path: str = "features/audio/seg.npy",
    pose_raw_path: str = "poses/raw/seg.npy",
    pose_norm_path: str = "poses/normalized/seg.npy",
) -> DatasetRecord:
    return DatasetRecord(
        segment_id=segment_id,
        video_id=video_id,
        time_start=time_start,
        time_end=time_end,
        bpm=bpm,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        mel_path=mel_path,
        pose_raw_path=pose_raw_path,
        pose_norm_path=pose_norm_path,
    )


# ---------------------------------------------------------------------------
# write_jsonl
# ---------------------------------------------------------------------------


class TestWriteJsonl:
    def test_creates_file(self, tmp_path: Path):
        path = tmp_path / "dataset" / "metadata.jsonl"
        write_jsonl([make_record()], path)
        assert path.exists()

    def test_creates_parent_dirs(self, tmp_path: Path):
        path = tmp_path / "a" / "b" / "c" / "out.jsonl"
        write_jsonl([make_record()], path)
        assert path.exists()

    def test_empty_list_writes_empty_file(self, tmp_path: Path):
        path = tmp_path / "out.jsonl"
        write_jsonl([], path)
        assert path.exists()
        assert path.read_bytes().strip() == b""

    def test_line_count_matches_record_count(self, tmp_path: Path):
        records = [
            make_record(segment_id=f"vid0001_seg{i:04d}") for i in range(5)
        ]
        path = tmp_path / "out.jsonl"
        write_jsonl(records, path)
        lines = [line for line in path.read_bytes().splitlines() if line.strip()]
        assert len(lines) == 5

    def test_each_line_is_valid_json(self, tmp_path: Path):
        records = [make_record(segment_id=f"vid0001_seg{i:04d}") for i in range(3)]
        path = tmp_path / "out.jsonl"
        write_jsonl(records, path)
        for line in path.read_bytes().splitlines():
            if line.strip():
                obj = orjson.loads(line)
                assert isinstance(obj, dict)

    def test_round_trip_field_equality(self, tmp_path: Path):
        original = make_record(segment_id="vid0001_seg0000", bpm=130.0, time_end=5.0)
        path = tmp_path / "out.jsonl"
        write_jsonl([original], path)

        line = next(line for line in path.read_bytes().splitlines() if line.strip())
        loaded = DatasetRecord.model_validate(orjson.loads(line))

        assert loaded.segment_id == original.segment_id
        assert loaded.bpm == pytest.approx(original.bpm)
        assert loaded.time_end == pytest.approx(original.time_end)
        assert loaded.mel_path == original.mel_path
        assert loaded.pose_raw_path == original.pose_raw_path

    def test_round_trip_multiple_records(self, tmp_path: Path):
        records = [
            make_record(segment_id=f"vid0001_seg{i:04d}", time_start=i * 4.0, time_end=i * 4.0 + 4.0)
            for i in range(4)
        ]
        path = tmp_path / "out.jsonl"
        write_jsonl(records, path)

        loaded = []
        for line in path.read_bytes().splitlines():
            if line.strip():
                loaded.append(DatasetRecord.model_validate(orjson.loads(line)))

        assert len(loaded) == 4
        for orig, reloaded in zip(records, loaded, strict=False):
            assert reloaded.segment_id == orig.segment_id
            assert reloaded.time_start == pytest.approx(orig.time_start)

    def test_overwrites_existing_file(self, tmp_path: Path):
        path = tmp_path / "out.jsonl"
        # Write 3 records first
        write_jsonl([make_record(segment_id=f"seg{i}") for i in range(3)], path)
        # Overwrite with 1 record
        write_jsonl([make_record(segment_id="only_one")], path)
        lines = [line for line in path.read_bytes().splitlines() if line.strip()]
        assert len(lines) == 1
        obj = orjson.loads(lines[0])
        assert obj["segment_id"] == "only_one"
