"""Artifact resolution and safe array loading for the review UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dance_dataset_builder.domain.models import AbsoluteTrajectory, DatasetRecord
from dance_dataset_builder.review.models import MelAsset, PoseAsset, SegmentAssets, TrajectoryAsset


def resolve_output_path(raw_path: str, output_root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path

    parts = path.parts
    if parts and parts[0] in {output_root.name, "output"}:
        path = Path(*parts[1:])
    return output_root / path


def load_segment_assets(record: DatasetRecord, *, output_root: Path) -> SegmentAssets:
    segment_duration = max(record.time_end - record.time_start, 0.0)
    mel = load_mel_asset_path(record.mel_path, output_root, segment_duration=segment_duration)
    pose = load_pose_asset_path(record.pose_norm_path, output_root, segment_duration=segment_duration)
    trajectory = _load_trajectory_asset(record.trajectory_path, output_root)
    return SegmentAssets(
        mel=mel,
        pose=pose,
        trajectory=trajectory,
        world_travel_available=trajectory.available,
    )


def load_mel_asset_path(raw_path: str, output_root: Path, *, segment_duration: float) -> MelAsset:
    path = resolve_output_path(raw_path, output_root)
    try:
        array = np.load(path)
    except FileNotFoundError:
        return MelAsset(path=str(path), error=f"Missing mel array: {path}")
    except Exception as exc:
        return MelAsset(path=str(path), error=f"Could not load mel array: {exc}")

    if array.ndim != 2:
        return MelAsset(
            path=str(path),
            shape=list(array.shape),
            error=f"Expected 2D mel array, got {array.ndim}D",
        )

    values = array.astype(np.float32, copy=False).tolist()
    display_values = _mel_display_values(array)
    seconds_per_column = None
    if array.shape[0] > 0 and segment_duration > 0:
        seconds_per_column = segment_duration / float(array.shape[0])
    return MelAsset(
        path=str(path),
        shape=list(array.shape),
        values=_coerce_matrix(values),
        display_values=display_values,
        seconds_per_column=seconds_per_column,
    )


def load_pose_asset_path(raw_path: str, output_root: Path, *, segment_duration: float) -> PoseAsset:
    path = resolve_output_path(raw_path, output_root)
    try:
        array = np.load(path)
    except FileNotFoundError:
        return PoseAsset(path=str(path), error=f"Missing pose array: {path}")
    except Exception as exc:
        return PoseAsset(path=str(path), error=f"Could not load pose array: {exc}")

    if array.ndim != 3:
        return PoseAsset(
            path=str(path),
            shape=list(array.shape),
            error=f"Expected 3D pose array, got {array.ndim}D",
        )

    frames = array.astype(np.float32, copy=False).tolist()
    fps = None
    duration = None
    if segment_duration > 0:
        duration = segment_duration
        fps = float(array.shape[0]) / segment_duration
    return PoseAsset(
        path=str(path),
        shape=list(array.shape),
        frames=_coerce_frames(frames),
        fps=fps,
        duration=duration,
    )


def _load_trajectory_asset(
    trajectory_path: str | None,
    output_root: Path,
) -> TrajectoryAsset:
    if not trajectory_path:
        return TrajectoryAsset(available=False, error="no trajectory path on record")

    path = resolve_output_path(trajectory_path, output_root)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return TrajectoryAsset(path=str(path), available=False, error=f"Missing trajectory: {path}")
    except Exception as exc:
        return TrajectoryAsset(path=str(path), available=False, error=f"Could not read trajectory: {exc}")

    try:
        traj = AbsoluteTrajectory.model_from_json_bytes(data)
    except Exception as exc:
        return TrajectoryAsset(path=str(path), available=False, error=f"Could not parse trajectory: {exc}")

    return TrajectoryAsset(
        path=str(path),
        n_frames=len(traj.timestamps),
        timestamps=traj.timestamps,
        hip_midpoints_xyz=traj.hip_midpoints_xyz,
        available=True,
    )


def _coerce_matrix(values: list[list[Any]]) -> list[list[float]]:
    return [[float(item) for item in row] for row in values]


def _mel_display_values(array: np.ndarray) -> list[list[int]]:
    if array.size == 0:
        return []

    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return [[0 for _ in range(array.shape[0])] for _ in range(array.shape[1])]

    value_min = float(finite.min())
    value_max = float(finite.max())
    if value_max <= value_min:
        normalized = np.zeros_like(array, dtype=np.float32)
    else:
        normalized = (array.astype(np.float32, copy=False) - value_min) / (value_max - value_min)

    normalized = np.clip(normalized, 0.0, 1.0)
    return np.rint(normalized.T * 255.0).astype(np.uint8).tolist()


def _coerce_frames(frames: list[list[list[Any]]]) -> list[list[list[float]]]:
    return [[[float(coord) for coord in point] for point in frame] for frame in frames]
