from __future__ import annotations

from pathlib import Path

import numpy as np

from dance_dataset_builder.domain.models import TrainingSample
from dance_dataset_builder.training.data import (
    TrainingSampleDataset,
    load_training_sample_metadata,
    load_training_sample_spec,
)


def _write_training_artifacts(tmp_path: Path) -> Path:
    output_root = tmp_path / "output"
    training_root = output_root / "training"
    (training_root / "audio_context").mkdir(parents=True, exist_ok=True)
    (training_root / "pose_target").mkdir(parents=True, exist_ok=True)

    audio_path = training_root / "audio_context" / "sample0.npy"
    pose_path = training_root / "pose_target" / "sample0.npy"
    np.save(audio_path, np.ones((86, 128), dtype=np.float32))
    np.save(pose_path, np.ones((20, 33, 3), dtype=np.float32))

    (training_root / "spec.json").write_text(
        (
            '{"audio_context_seconds":2.0,"audio_frame_count":86,'
            '"pose_history_seconds":0.0,"pose_history_frame_count":0,'
            '"pose_target_seconds":1.0,"pose_target_frame_count":20,'
            '"sample_stride_seconds":0.5}'
        ),
        encoding="utf-8",
    )
    sample = TrainingSample(
        sample_id="sample0",
        segment_id="seg1",
        video_id="vid1",
        split="train",
        audio_start_time=0.0,
        audio_end_time=2.0,
        target_start_time=2.0,
        target_end_time=3.0,
        bpm=120.0,
        beat_timestamps=[0.5, 1.0],
        audio_context_path=str(audio_path),
        pose_target_path=str(pose_path),
    )
    (training_root / "metadata.jsonl").write_bytes(sample.model_dump_json_bytes() + b"\n")
    return output_root


def test_load_training_sample_spec(tmp_path: Path) -> None:
    output_root = _write_training_artifacts(tmp_path)

    spec = load_training_sample_spec(output_root)

    assert spec.audio_context_seconds == 2.0
    assert spec.audio_frame_count == 86
    assert spec.pose_target_frame_count == 20


def test_training_sample_dataset_reads_arrays(tmp_path: Path) -> None:
    output_root = _write_training_artifacts(tmp_path)

    samples = load_training_sample_metadata(output_root)
    dataset = TrainingSampleDataset.from_output_root(output_root, split="train")

    assert len(samples) == 1
    assert len(dataset) == 1
    item = dataset[0]
    assert item["sample_id"] == "sample0"
    assert item["audio_context"].shape == (86, 128)
    assert item["pose_history"] is None
    assert item["pose_target"].shape == (20, 33, 3)


def test_training_sample_dataset_filters_by_split(tmp_path: Path) -> None:
    output_root = _write_training_artifacts(tmp_path)
    training_root = output_root / "training"
    audio_path = training_root / "audio_context" / "sample1.npy"
    pose_path = training_root / "pose_target" / "sample1.npy"
    np.save(audio_path, np.zeros((86, 128), dtype=np.float32))
    np.save(pose_path, np.zeros((20, 33, 3), dtype=np.float32))
    sample = TrainingSample(
        sample_id="sample1",
        segment_id="seg2",
        video_id="vid2",
        split="val",
        audio_start_time=0.0,
        audio_end_time=2.0,
        target_start_time=2.0,
        target_end_time=3.0,
        bpm=120.0,
        beat_timestamps=[0.5],
        audio_context_path=str(audio_path),
        pose_target_path=str(pose_path),
    )
    with (training_root / "metadata.jsonl").open("ab") as handle:
        handle.write(sample.model_dump_json_bytes() + b"\n")

    train_dataset = TrainingSampleDataset.from_output_root(output_root, split="train")
    val_dataset = TrainingSampleDataset.from_output_root(output_root, split="val")

    assert len(train_dataset) == 1
    assert len(val_dataset) == 1
