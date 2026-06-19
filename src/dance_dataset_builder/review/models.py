"""Models used by the local segment review app."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field

from dance_dataset_builder.domain.models import _Base

ReviewStatus = Literal["approved", "rejected", "needs_attention"]


def utc_timestamp() -> str:
    """Return a stable UTC timestamp for persisted review records."""
    return (
        datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )


class ReviewAnnotation(_Base):
    segment_id: str
    status: ReviewStatus
    note: str = ""
    updated_at: str = Field(default_factory=utc_timestamp)


class MelAsset(_Base):
    path: str | None = None
    shape: list[int] | None = None
    values: list[list[float]] | None = None
    display_values: list[list[int]] | None = None
    seconds_per_column: float | None = None
    error: str | None = None


class PoseAsset(_Base):
    path: str | None = None
    shape: list[int] | None = None
    frames: list[list[list[float]]] | None = None
    fps: float | None = None
    duration: float | None = None
    error: str | None = None


class TrajectoryAsset(_Base):
    """World-space hip-midpoint trajectory for a segment."""

    path: str | None = None
    n_frames: int | None = None
    timestamps: list[float] | None = None
    hip_midpoints_xyz: list[list[float]] | None = None
    available: bool = False
    error: str | None = None


class SegmentAssets(_Base):
    mel: MelAsset
    pose: PoseAsset
    """Normalized (body-centered) pose — used for body-shape inspection."""

    target_pose: PoseAsset | None = None
    """Optional comparison pose, used for baseline prediction vs target inspection."""

    trajectory: TrajectoryAsset = Field(default_factory=TrajectoryAsset)
    """World-space trajectory — used for whole-body travel rendering."""

    world_travel_available: bool = False
    """True when trajectory loaded successfully and world-travel view can render."""


class AudioClip(_Base):
    segment_id: str
    video_id: str
    path: Path
    context_path: Path
    time_start: float
    time_end: float
    duration: float
