from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dance_dataset_builder.domain.models import AbsoluteTrajectory, DatasetRecord
from dance_dataset_builder.review.assets import load_segment_assets, _load_trajectory_asset


def make_record(
    segment_id: str = "seg1",
    trajectory_path: str | None = None,
) -> DatasetRecord:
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
        trajectory_path=trajectory_path,
    )


def write_trajectory(path: Path, n_frames: int = 4) -> None:
    traj = AbsoluteTrajectory(
        timestamps=[i / 30.0 for i in range(n_frames)],
        hip_midpoints_xyz=[[i * 0.01, 0.0, 0.0] for i in range(n_frames)],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(traj.model_dump_json_bytes())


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


def test_load_segment_assets_includes_trajectory_field(tmp_path: Path) -> None:
    record = make_record()
    mel_path = tmp_path / "features" / "audio" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.zeros((4, 3), dtype=np.float32))

    result = load_segment_assets(record, output_root=tmp_path)

    assert result.trajectory is not None
    assert result.world_travel_available is False


def test_load_segment_assets_world_travel_available_when_trajectory_present(tmp_path: Path) -> None:
    traj_path = tmp_path / "trajectories" / "seg1.json"
    write_trajectory(traj_path, n_frames=4)
    record = make_record(trajectory_path=str(traj_path))
    mel_path = tmp_path / "features" / "audio" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.zeros((4, 3), dtype=np.float32))

    result = load_segment_assets(record, output_root=tmp_path)

    assert result.world_travel_available is True
    assert result.trajectory.available is True
    assert result.trajectory.n_frames == 4
    assert result.trajectory.timestamps is not None
    assert result.trajectory.hip_midpoints_xyz is not None


def test_load_segment_assets_trajectory_error_when_file_missing(tmp_path: Path) -> None:
    record = make_record(trajectory_path="output/trajectories/seg1.json")
    mel_path = tmp_path / "features" / "audio" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.zeros((4, 3), dtype=np.float32))

    result = load_segment_assets(record, output_root=tmp_path)

    assert result.world_travel_available is False
    assert result.trajectory.available is False
    assert result.trajectory.error is not None


def test_load_segment_assets_pose_uses_normalized_not_raw(tmp_path: Path) -> None:
    record = make_record()
    mel_path = tmp_path / "features" / "audio" / "seg1.npy"
    norm_path = tmp_path / "poses" / "normalized" / "seg1.npy"
    raw_path = tmp_path / "poses" / "raw" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    norm_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.zeros((4, 3), dtype=np.float32))
    np.save(norm_path, np.ones((4, 3, 3), dtype=np.float32) * 2.0)
    np.save(raw_path, np.ones((4, 3, 3), dtype=np.float32) * 7.0)

    result = load_segment_assets(record, output_root=tmp_path)

    assert result.pose.error is None
    assert result.pose.frames[0][0][0] == 2.0


def test_load_segment_assets_payload_is_serializable_with_trajectory(tmp_path: Path) -> None:
    traj_path = tmp_path / "trajectories" / "seg1.json"
    write_trajectory(traj_path, n_frames=3)
    record = make_record(trajectory_path=str(traj_path))
    mel_path = tmp_path / "features" / "audio" / "seg1.npy"
    pose_path = tmp_path / "poses" / "normalized" / "seg1.npy"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.zeros((4, 3), dtype=np.float32))
    np.save(pose_path, np.zeros((3, 3, 3), dtype=np.float32))

    result = load_segment_assets(record, output_root=tmp_path)
    dumped = result.model_dump(mode="json")

    assert dumped["world_travel_available"] is True
    assert dumped["trajectory"]["n_frames"] == 3
    assert len(dumped["trajectory"]["timestamps"]) == 3
    assert len(dumped["trajectory"]["hip_midpoints_xyz"]) == 3


def test_load_trajectory_asset_no_path_returns_unavailable() -> None:
    from dance_dataset_builder.review.assets import _load_trajectory_asset
    result = _load_trajectory_asset(None, Path("/unused"))
    assert result.available is False
    assert result.error is not None


def test_load_trajectory_asset_missing_file_returns_unavailable(tmp_path: Path) -> None:
    from dance_dataset_builder.review.assets import _load_trajectory_asset
    result = _load_trajectory_asset(str(tmp_path / "missing.json"), tmp_path)
    assert result.available is False
    assert result.error is not None


def test_load_trajectory_asset_invalid_json_returns_unavailable(tmp_path: Path) -> None:
    from dance_dataset_builder.review.assets import _load_trajectory_asset
    bad_path = tmp_path / "bad.json"
    bad_path.write_bytes(b"not valid json {{")
    result = _load_trajectory_asset(str(bad_path), tmp_path)
    assert result.available is False
    assert result.error is not None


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
