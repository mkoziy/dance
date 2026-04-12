"""Segment quality filter.

Provides ``filter_segment``, which decides whether a beat-aligned Segment
meets the configured quality thresholds before it is included in the dataset.
"""

from __future__ import annotations

import numpy as np

from dance_dataset_builder.config.schema import SegmentationConfig
from dance_dataset_builder.domain.models import Segment
from dance_dataset_builder.utils.alignment import AlignmentGrid


def filter_segment(
    segment: Segment,
    grid: AlignmentGrid,
    pose_raw: np.ndarray,
    config: SegmentationConfig,
) -> bool:
    """Return True if *segment* passes all quality gates.

    Rejection conditions (any one triggers rejection):

    - Duration (``time_end - time_start``) is below ``config.min_duration``.
    - Frame range is empty (``frame_start >= frame_end``).
    - Pose slice is empty after clamping to the video length.
    - Visible-frame ratio (frames where the detector fired) is below
      ``config.min_visible_joint_ratio``.

    Parameters
    ----------
    segment:
        The Segment to evaluate.
    grid:
        AlignmentGrid for this video (reserved for future beat-confidence
        checks; not directly used by the current implementation).
    pose_raw:
        Full-video raw pose array, shape [F, 33, 3].  Zero-filled frames
        indicate detector dropout.
    config:
        Segmentation configuration supplying the rejection thresholds.

    Returns
    -------
    bool
        ``True`` if the segment should be kept, ``False`` if it should be
        discarded.
    """
    # --- Duration check ---
    duration = segment.time_end - segment.time_start
    if duration < config.min_duration:
        return False

    # --- Frame range check ---
    frame_start = segment.frame_start
    frame_end = segment.frame_end
    if frame_start >= frame_end:
        return False

    # --- Bounds-clamp against actual pose array length ---
    n_frames_video = pose_raw.shape[0]
    actual_end = min(frame_end, n_frames_video)
    if actual_end <= frame_start:
        return False

    # --- Visible-frame (dancer visibility) check ---
    pose_slice = pose_raw[frame_start:actual_end]  # [F_seg, 33, 3]
    n_seg_frames = pose_slice.shape[0]
    if n_seg_frames == 0:
        return False

    # A frame is considered "visible" when the detector fired, i.e. at least
    # one keypoint is non-zero.  Zero-filled frames represent detector dropout.
    frame_magnitudes = np.abs(pose_slice).sum(axis=(1, 2))  # [F_seg]
    visible_ratio = float((frame_magnitudes > 0).sum()) / n_seg_frames
    if visible_ratio < config.min_visible_joint_ratio:
        return False

    return True
