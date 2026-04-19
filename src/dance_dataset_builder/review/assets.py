"""Artifact resolution and safe array loading for the review UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dance_dataset_builder.domain.models import DatasetRecord
from dance_dataset_builder.review.models import MelAsset, PoseAsset, SegmentAssets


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
    mel = _load_mel_asset(record.mel_path, output_root, segment_duration=segment_duration)
    pose = _load_pose_asset(record.pose_norm_path, output_root, segment_duration=segment_duration)
    if pose.error is not None and record.pose_raw_path and record.pose_raw_path != record.pose_norm_path:
        raw_pose = _load_pose_asset(record.pose_raw_path, output_root, segment_duration=segment_duration)
        if raw_pose.error is None:
            pose = raw_pose
    return SegmentAssets(mel=mel, pose=pose)


def _load_mel_asset(raw_path: str, output_root: Path, *, segment_duration: float) -> MelAsset:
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


def _load_pose_asset(raw_path: str, output_root: Path, *, segment_duration: float) -> PoseAsset:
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
