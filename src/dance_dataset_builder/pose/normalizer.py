"""Pose normalization: hip-centred, torso-length scaled.

Normalisation steps
-------------------
1. Translate all landmarks so the hip midpoint is at the origin (0, 0, 0).
2. Scale uniformly by 1 / torso_length, where torso_length is the mean of the
   left and right shoulder-to-hip distances.  After scaling, the torso length
   equals 1.0.

The z-axis (depth) is preserved and scaled identically to x and y.
"""

from __future__ import annotations

import numpy as np

# MediaPipe landmark indices
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP = 23
_RIGHT_HIP = 24

_MIN_TORSO_LENGTH = 1e-6  # guard against degenerate poses


def normalize_pose(raw: np.ndarray) -> np.ndarray:
    """Hip-centred, torso-length normalised pose array.

    Args:
        raw: float32 array of shape [F, 33, 3] — raw world coordinates in
             metres as returned by ``extract_pose_sequence``.

    Returns:
        float32 array of shape [F, 33, 3] with hip midpoint at (0, 0, 0) and
        torso length == 1.0 per frame.

    Notes:
        Frames where the torso length is effectively zero (all-zero dropout
        frames) are left as zeros after translation — the scale step is skipped
        for those frames to avoid division by zero.
    """
    if raw.ndim != 3 or raw.shape[1:] != (33, 3):
        raise ValueError(f"Expected shape [F, 33, 3], got {raw.shape}")

    out = raw.copy()
    n_frames = raw.shape[0]

    for f in range(n_frames):
        frame = out[f]  # [33, 3]

        # --- Step 1: translate so hip midpoint is at origin ---
        hip_mid = 0.5 * (frame[_LEFT_HIP] + frame[_RIGHT_HIP])
        frame -= hip_mid

        # --- Step 2: scale by 1 / torso_length ---
        torso_length = _compute_torso_length(frame)
        if torso_length > _MIN_TORSO_LENGTH:
            frame /= torso_length

    return out


def _compute_torso_length(frame: np.ndarray) -> float:
    """Mean shoulder–hip distance for a single (already hip-centred) frame.

    The torso length is defined as the average of:
    - left shoulder to left hip distance
    - right shoulder to right hip distance

    Args:
        frame: [33, 3] array, hip-centred (hip midpoint at origin).
    """
    left_dist = float(np.linalg.norm(frame[_LEFT_SHOULDER] - frame[_LEFT_HIP]))
    right_dist = float(np.linalg.norm(frame[_RIGHT_SHOULDER] - frame[_RIGHT_HIP]))
    return (left_dist + right_dist) / 2.0
