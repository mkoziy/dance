"""Dataset assembly helpers.

Provides utilities to:
- Slice per-segment pose and mel arrays from full-video arrays and write them
  to disk, returning an updated Segment with filled-in paths.
- Assemble a DatasetRecord from a Segment and its source AudioFeatures /
  PoseSequence metadata.
- Validate a DatasetRecord for missing paths, bad timestamps, and NaN values.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from dance_dataset_builder.domain.models import (
    AbsoluteTrajectory,
    AudioFeatures,
    DatasetRecord,
    PoseSequence,
    Segment,
)
from dance_dataset_builder.utils.alignment import AlignmentGrid, mel_frames_for_beats

_LEFT_HIP = 23
_RIGHT_HIP = 24


def save_segment_arrays(
    segment: Segment,
    grid: AlignmentGrid,
    pose_raw: np.ndarray,
    pose_norm: np.ndarray,
    mel: np.ndarray,
    output_root: Path,
    *,
    pose_sequence: PoseSequence | None = None,
) -> Segment:
    """Slice and save per-segment pose, mel, and (optionally) trajectory arrays.

    Pose arrays are sliced using the frame indices already stored in the
    Segment (``frame_start`` / ``frame_end``).  The mel spectrogram is sliced
    using beat-level alignment via ``mel_frames_for_beats`` so no resampling
    is needed — each stream stays at its native frame rate.

    When *pose_sequence* is supplied, per-frame timestamps are aligned to the
    segment's frame range and an absolute trajectory artifact is also derived
    and persisted under ``trajectories/``.

    Parameters
    ----------
    segment:
        Segment record whose ``frame_start`` / ``frame_end`` and
        ``beat_start`` / ``beat_end`` index into the full-video arrays.
    grid:
        AlignmentGrid for this video, used to map beat positions to mel
        frame indices.
    pose_raw:
        Full-video raw pose array, shape ``[F, 33, 3]``.
    pose_norm:
        Full-video normalised pose array, shape ``[F, 33, 3]``.
    mel:
        Full-video mel spectrogram, shape ``[mel_frames, mel_bins]``.
    output_root:
        Pipeline output root; arrays are written under
        ``poses/raw/``, ``poses/normalized/``, ``features/audio/``, and
        optionally ``trajectories/``.
    pose_sequence:
        When provided, its ``frame_timestamps`` are sliced to the segment's
        frame range and used to derive an absolute trajectory artifact.

    Returns
    -------
    Segment
        A copy of *segment* with ``pose_raw_path``, ``pose_norm_path``,
        ``mel_path``, and (when *pose_sequence* is given) ``trajectory_path``
        filled in.
    """
    seg_id = segment.id

    # --- pose slices (stay at video fps) ---
    pose_raw_slice = pose_raw[segment.frame_start : segment.frame_end]
    pose_norm_slice = pose_norm[segment.frame_start : segment.frame_end]

    # --- mel slice (stay at mel frame rate) ---
    mel_slice = mel_frames_for_beats(grid, segment.beat_start, segment.beat_end)
    mel_slice_arr = mel[mel_slice.start : mel_slice.stop]

    # --- output directories ---
    poses_raw_dir = output_root / "poses" / "raw"
    poses_norm_dir = output_root / "poses" / "normalized"
    features_audio_dir = output_root / "features" / "audio"

    poses_raw_dir.mkdir(parents=True, exist_ok=True)
    poses_norm_dir.mkdir(parents=True, exist_ok=True)
    features_audio_dir.mkdir(parents=True, exist_ok=True)

    # --- write arrays ---
    pose_raw_path = poses_raw_dir / f"{seg_id}.npy"
    pose_norm_path = poses_norm_dir / f"{seg_id}.npy"
    mel_path = features_audio_dir / f"{seg_id}.npy"

    np.save(pose_raw_path, pose_raw_slice)
    np.save(pose_norm_path, pose_norm_slice)
    np.save(mel_path, mel_slice_arr)

    updated = segment.model_copy(
        update={
            "pose_raw_path": str(pose_raw_path),
            "pose_norm_path": str(pose_norm_path),
            "mel_path": str(mel_path),
        }
    )

    if pose_sequence is not None:
        frame_timestamps = pose_sequence.frame_timestamps[
            segment.frame_start : segment.frame_end
        ]
        updated = save_segment_trajectory(updated, pose_raw_slice, frame_timestamps, output_root)

    return updated


def extract_hip_trajectory(
    pose_raw_slice: np.ndarray,
    frame_timestamps: list[float],
) -> AbsoluteTrajectory:
    """Derive per-frame hip midpoint positions from a raw pose slice.

    Parameters
    ----------
    pose_raw_slice:
        Raw pose array for a single segment, shape ``[F, 33, 3]``.
    frame_timestamps:
        Timestamps in seconds aligned to each frame, length must equal ``F``.

    Returns
    -------
    AbsoluteTrajectory

    Raises
    ------
    ValueError
        If ``pose_raw_slice`` has wrong number of dimensions or if the number
        of timestamps does not match the number of frames.
    """
    if pose_raw_slice.ndim != 3 or pose_raw_slice.shape[1:] != (33, 3):
        raise ValueError(f"Expected shape [F, 33, 3], got {pose_raw_slice.shape}")
    n_frames = pose_raw_slice.shape[0]
    if len(frame_timestamps) != n_frames:
        raise ValueError(
            f"frame_timestamps length {len(frame_timestamps)} != n_frames {n_frames}"
        )

    hip_mids = (
        0.5 * (pose_raw_slice[:, _LEFT_HIP, :] + pose_raw_slice[:, _RIGHT_HIP, :])
    ).tolist()

    return AbsoluteTrajectory(
        timestamps=list(frame_timestamps),
        hip_midpoints_xyz=hip_mids,
    )


def save_segment_trajectory(
    segment: Segment,
    pose_raw_slice: np.ndarray,
    frame_timestamps: list[float],
    output_root: Path,
) -> Segment:
    """Derive and persist the absolute trajectory artifact for a segment.

    Parameters
    ----------
    segment:
        Segment record whose ``id`` is used to name the output file.
    pose_raw_slice:
        Raw pose array for this segment, shape ``[F, 33, 3]``.
    frame_timestamps:
        Timestamps in seconds for each frame in the slice.
    output_root:
        Pipeline output root; trajectory is written under
        ``trajectories/``.

    Returns
    -------
    Segment
        A copy of *segment* with ``trajectory_path`` filled in.
    """
    trajectory = extract_hip_trajectory(pose_raw_slice, frame_timestamps)

    traj_dir = output_root / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    traj_path = traj_dir / f"{segment.id}.json"
    traj_path.write_bytes(trajectory.model_dump_json_bytes())

    return segment.model_copy(update={"trajectory_path": str(traj_path)})


def assemble_record(
    segment: Segment,
    audio_features: AudioFeatures,
    pose_sequence: PoseSequence,
) -> DatasetRecord:
    """Build a DatasetRecord from a Segment and its source metadata.

    The segment is expected to have its array paths already populated (e.g.
    after ``save_segment_arrays``).

    Parameters
    ----------
    segment:
        Segment with paths filled in.
    audio_features:
        AudioFeatures for the segment's video (not currently used to populate
        additional fields but kept for future extensibility).
    pose_sequence:
        PoseSequence for the segment's video (same note).

    Returns
    -------
    DatasetRecord
    """
    return DatasetRecord(
        segment_id=segment.id,
        video_id=segment.video_id,
        time_start=segment.time_start,
        time_end=segment.time_end,
        bpm=segment.bpm,
        beat_timestamps=segment.beat_timestamps,
        mel_path=segment.mel_path,
        pose_raw_path=segment.pose_raw_path,
        pose_norm_path=segment.pose_norm_path,
        trajectory_path=segment.trajectory_path,
        motion_features=segment.motion_features,
        audio_features=segment.audio_features,
        cluster_id=segment.cluster_id,
        split=segment.split,
        qa=segment.qa,
    )


def _check_nan_dict(d: dict[str, Any], label: str) -> list[str]:
    """Return error strings for any NaN float values in *d*."""
    errors: list[str] = []
    for k, v in d.items():
        if isinstance(v, float) and math.isnan(v):
            errors.append(f"{label}[{k!r}] is NaN")
    return errors


def validate_record(record: DatasetRecord) -> list[str]:
    """Validate a DatasetRecord for common quality issues.

    Checks:
    - Non-empty array paths (``mel_path``, ``pose_raw_path``, ``pose_norm_path``)
    - ``time_end > time_start``
    - ``bpm > 0``
    - Non-empty ``beat_timestamps``
    - No NaN values in ``motion_features`` or ``audio_features`` dicts

    Parameters
    ----------
    record:
        DatasetRecord to validate.

    Returns
    -------
    list[str]
        Empty list if the record is valid; otherwise one or more human-readable
        error strings.
    """
    errors: list[str] = []

    if not record.mel_path:
        errors.append("mel_path is empty")
    if not record.pose_raw_path:
        errors.append("pose_raw_path is empty")
    if not record.pose_norm_path:
        errors.append("pose_norm_path is empty")

    if record.time_end <= record.time_start:
        errors.append(
            f"time_end ({record.time_end}) must be greater than "
            f"time_start ({record.time_start})"
        )

    if record.bpm <= 0:
        errors.append(f"bpm ({record.bpm}) must be positive")

    if not record.beat_timestamps:
        errors.append("beat_timestamps is empty")

    if record.motion_features:
        errors.extend(_check_nan_dict(record.motion_features, "motion_features"))

    if record.audio_features:
        errors.extend(_check_nan_dict(record.audio_features, "audio_features"))

    return errors
