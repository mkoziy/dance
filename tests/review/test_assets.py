from __future__ import annotations

from pathlib import Path

import numpy as np

from dance_dataset_builder.domain.models import DatasetRecord
from dance_dataset_builder.review.assets import load_segment_assets


def make_record(segment_id: str = "seg1") -> DatasetRecord:
    return DatasetRecord(
        segment_id=segment_id,
        video_id="vid1",
        time_start=1.0,
        time_end=3.0,
        bpm=120.0,
        beat_timestamps=[1.0, 2.0],
        mel_path=f"output/features/audio/{segment_id}.npy",
        pose_raw_path=f"output/poses/raw/{segment_id}.npy",
        pose_norm_path=f"output/poses/normalized/{segment_id}.npy",
    )


def test_load_segment_assets_reports_missing_pose_without_crashing(tmp_path: Path) -> None:
    record = make_record()
    mel_path = tmp_path / "features" / "audio" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.zeros((4, 3), dtype=np.float32))

    result = load_segment_assets(record, output_root=tmp_path)

    assert result.pose.error is not None
    assert result.mel.error is None
    assert result.mel.seconds_per_column == 0.5


def test_load_segment_assets_returns_serializable_payloads(tmp_path: Path) -> None:
    record = make_record()
    mel_path = tmp_path / "features" / "audio" / "seg1.npy"
    pose_path = tmp_path / "poses" / "normalized" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.arange(12, dtype=np.float32).reshape(4, 3))
    np.save(pose_path, np.arange(36, dtype=np.float32).reshape(4, 3, 3))

    result = load_segment_assets(record, output_root=tmp_path)

    assert result.mel.shape == [4, 3]
    assert result.mel.seconds_per_column == 0.5
    assert result.pose.shape == [4, 3, 3]
    assert result.pose.fps == 2.0
    assert result.pose.duration == 2.0
    assert result.pose.frames[0][0] == [0.0, 1.0, 2.0]


def test_load_segment_assets_prepares_display_ready_mel_values(tmp_path: Path) -> None:
    record = make_record()
    mel_path = tmp_path / "features" / "audio" / "seg1.npy"
    pose_path = tmp_path / "poses" / "normalized" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        mel_path,
        np.asarray(
            [
                [-80.0, -60.0, -40.0],
                [-20.0, -10.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )
    np.save(pose_path, np.zeros((2, 3, 3), dtype=np.float32))

    result = load_segment_assets(record, output_root=tmp_path)

    assert result.mel.display_values == [
        [0, 191],
        [64, 223],
        [128, 255],
    ]
