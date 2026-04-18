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
    mel = _load_mel_asset(record.mel_path, output_root)
    pose = _load_pose_asset(record.pose_norm_path, output_root)
    if pose.error is not None and record.pose_raw_path and record.pose_raw_path != record.pose_norm_path:
        raw_pose = _load_pose_asset(record.pose_raw_path, output_root)
        if raw_pose.error is None:
            pose = raw_pose
    return SegmentAssets(mel=mel, pose=pose)


def _load_mel_asset(raw_path: str, output_root: Path) -> MelAsset:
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
    return MelAsset(path=str(path), shape=list(array.shape), values=_coerce_matrix(values))


def _load_pose_asset(raw_path: str, output_root: Path) -> PoseAsset:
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
    return PoseAsset(path=str(path), shape=list(array.shape), frames=_coerce_frames(frames))


def _coerce_matrix(values: list[list[Any]]) -> list[list[float]]:
    return [[float(item) for item in row] for row in values]


def _coerce_frames(frames: list[list[list[Any]]]) -> list[list[list[float]]]:
    return [[[float(coord) for coord in point] for point in frame] for frame in frames]
