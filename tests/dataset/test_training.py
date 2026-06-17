from __future__ import annotations

from pathlib import Path

import numpy as np

from dance_dataset_builder.dataset.training import build_training_samples
from dance_dataset_builder.domain.models import DatasetRecord, TrainingSampleSpec


def _write_record(tmp_path: Path, *, duration: float = 4.0) -> DatasetRecord:
    output_root = tmp_path / "output"
    mel_path = output_root / "features" / "audio" / "seg1.npy"
    pose_path = output_root / "poses" / "normalized" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    pose_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(mel_path, np.arange(172 * 8, dtype=np.float32).reshape(172, 8))
    np.save(pose_path, np.arange(80 * 33 * 3, dtype=np.float32).reshape(80, 33, 3))

    return DatasetRecord(
        segment_id="seg1",
        video_id="vid1",
        time_start=0.0,
        time_end=duration,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        mel_path=str(mel_path),
        pose_raw_path=str(output_root / "poses" / "raw" / "seg1.npy"),
        pose_norm_path=str(pose_path),
        split="train",
    )


def test_build_training_samples_materializes_fixed_windows(tmp_path: Path) -> None:
    record = _write_record(tmp_path)
    spec = TrainingSampleSpec(
        audio_context_seconds=2.0,
        audio_frame_count=86,
        pose_history_seconds=1.0,
        pose_history_frame_count=20,
        pose_target_seconds=1.0,
        pose_target_frame_count=20,
        sample_stride_seconds=1.0,
    )

    samples = build_training_samples([record], spec, tmp_path / "output")

    assert [sample.sample_id for sample in samples] == [
        "seg1_sample0000",
        "seg1_sample0001",
    ]
    first = samples[0]
    assert first.audio_start_time == 0.0
    assert first.audio_end_time == 2.0
    assert first.target_start_time == 2.0
    assert first.target_end_time == 3.0
    assert first.split == "train"
    assert Path(first.audio_context_path).exists()
    assert Path(first.pose_history_path or "").exists()
    assert Path(first.pose_target_path).exists()
    assert np.load(first.audio_context_path).shape == (86, 8)
    assert np.load(first.pose_history_path).shape == (20, 33, 3)  # type: ignore[arg-type]
    assert np.load(first.pose_target_path).shape == (20, 33, 3)
    assert (tmp_path / "output" / "training" / "metadata.jsonl").exists()
    assert (tmp_path / "output" / "training" / "spec.json").exists()


def test_build_training_samples_skips_segments_too_short_for_contract(tmp_path: Path) -> None:
    record = _write_record(tmp_path, duration=2.5)
    spec = TrainingSampleSpec(
        audio_context_seconds=2.0,
        audio_frame_count=86,
        pose_history_seconds=1.0,
        pose_history_frame_count=20,
        pose_target_seconds=1.0,
        pose_target_frame_count=20,
        sample_stride_seconds=0.5,
    )

    samples = build_training_samples([record], spec, tmp_path / "output")

    assert samples == []
