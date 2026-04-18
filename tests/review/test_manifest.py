from __future__ import annotations

from pathlib import Path

from dance_dataset_builder.review.manifest import load_manifest


def test_load_manifest_reads_dataset_records(tmp_path: Path) -> None:
    path = tmp_path / "metadata.jsonl"
    path.write_text(
        '{"segment_id":"seg1","video_id":"vid1","time_start":0.0,"time_end":1.0,"bpm":120.0,'
        '"beat_timestamps":[0.0],"mel_path":"output/features/audio/seg1.npy",'
        '"pose_raw_path":"output/poses/raw/seg1.npy","pose_norm_path":"output/poses/normalized/seg1.npy"}\n',
        encoding="utf-8",
    )

    records = load_manifest(path)

    assert records[0].segment_id == "seg1"

