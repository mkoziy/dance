"""Pose quality assessment metrics."""

from __future__ import annotations

import numpy as np

from dance_dataset_builder.domain.models import QAMetrics

# Visibility threshold above which a joint is considered "visible"
_VISIBILITY_THRESHOLD = 0.5

# Majority threshold for body-part visibility checks
_MAJORITY_THRESHOLD = 0.5

# MediaPipe landmark indices for body parts
_FOOT_INDICES = [27, 28, 31, 32]  # ankles + foot indices
_TORSO_INDICES = [11, 12, 23, 24]  # shoulders + hips


def compute_pose_quality(
    keypoints: np.ndarray,
    confidence: np.ndarray,
) -> QAMetrics:
    """Compute quality metrics for a pose sequence.

    Args:
        keypoints: float32 [F, 33, 3] — raw or normalised pose array.  Frames
            with no detection should be zero-filled.
        confidence: float32 [F, 33] — per-joint visibility scores.

    Returns:
        QAMetrics populated from the provided arrays.

    Notes:
        A frame is considered a "dropout" (no pose detected) when the mean
        confidence across all joints is zero, which is the sentinel value used
        by ``extract_pose_sequence`` for undetected frames.
    """
    if keypoints.ndim != 3 or keypoints.shape[1:] != (33, 3):
        raise ValueError(f"Expected keypoints shape [F, 33, 3], got {keypoints.shape}")
    if confidence.ndim != 2 or confidence.shape[1] != 33:
        raise ValueError(f"Expected confidence shape [F, 33], got {confidence.shape}")
    if keypoints.shape[0] != confidence.shape[0]:
        raise ValueError("keypoints and confidence must have the same number of frames")

    n_frames = keypoints.shape[0]

    if n_frames == 0:
        return QAMetrics(
            visible_joint_ratio=0.0,
            consecutive_dropout_ratio=1.0,
            avg_confidence=0.0,
            feet_visible=False,
            torso_visible=False,
        )

    # --- Dropout detection ---
    # A frame is a dropout when mean confidence = 0 (sentinel for no detection)
    frame_mean_conf = confidence.mean(axis=1)  # [F]
    dropout_mask = frame_mean_conf == 0.0

    consecutive_dropout_ratio = float(dropout_mask.mean())

    # --- Visible joint ratio ---
    visible = confidence > _VISIBILITY_THRESHOLD  # [F, 33] bool
    visible_joint_ratio = float(visible.mean())

    # --- Average confidence (non-dropout frames only) ---
    non_dropout = ~dropout_mask
    avg_confidence = float(confidence[non_dropout].mean()) if non_dropout.any() else 0.0

    # --- Body-part visibility ---
    feet_visible = _body_part_visible(confidence, _FOOT_INDICES, non_dropout)
    torso_visible = _body_part_visible(confidence, _TORSO_INDICES, non_dropout)

    return QAMetrics(
        visible_joint_ratio=float(np.clip(visible_joint_ratio, 0.0, 1.0)),
        consecutive_dropout_ratio=float(np.clip(consecutive_dropout_ratio, 0.0, 1.0)),
        avg_confidence=float(np.clip(avg_confidence, 0.0, 1.0)),
        feet_visible=feet_visible,
        torso_visible=torso_visible,
    )


def _body_part_visible(
    confidence: np.ndarray,
    joint_indices: list[int],
    non_dropout: np.ndarray,
) -> bool:
    """Return True if the specified joints are mostly visible in non-dropout frames."""
    if not non_dropout.any():
        return False

    part_conf = confidence[non_dropout][:, joint_indices]  # [valid_frames, n_joints]
    mean_visibility = float((part_conf > _VISIBILITY_THRESHOLD).mean())
    return mean_visibility >= _MAJORITY_THRESHOLD
