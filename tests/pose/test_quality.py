"""Tests for pose/quality.py."""

from __future__ import annotations

import numpy as np
import pytest

from dance_dataset_builder.pose.quality import compute_pose_quality

_N_LANDMARKS = 33


def _make_arrays(
    n_frames: int,
    conf_value: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic keypoints and confidence with uniform confidence value."""
    keypoints = np.random.randn(n_frames, _N_LANDMARKS, 3).astype(np.float32)
    confidence = np.full((n_frames, _N_LANDMARKS), conf_value, dtype=np.float32)
    return keypoints, confidence


def _dropout_frame(confidence: np.ndarray, frame_idx: int) -> np.ndarray:
    """Zero out a single frame's confidence to simulate a dropout."""
    c = confidence.copy()
    c[frame_idx, :] = 0.0
    return c


class TestComputePoseQuality:
    def test_perfect_visibility(self) -> None:
        kp, conf = _make_arrays(10, conf_value=0.9)
        qa = compute_pose_quality(kp, conf)
        assert qa.visible_joint_ratio == pytest.approx(1.0, abs=1e-4)
        assert qa.consecutive_dropout_ratio == pytest.approx(0.0, abs=1e-4)
        assert qa.avg_confidence == pytest.approx(0.9, abs=1e-4)
        assert qa.torso_visible is True
        assert qa.feet_visible is True

    def test_zero_confidence_frame_counted_as_dropout(self) -> None:
        kp, conf = _make_arrays(10, conf_value=0.8)
        conf = _dropout_frame(conf, 0)
        conf = _dropout_frame(conf, 1)
        qa = compute_pose_quality(kp, conf)
        assert qa.consecutive_dropout_ratio == pytest.approx(2 / 10, abs=1e-4)

    def test_visible_joint_ratio_with_low_confidence(self) -> None:
        kp, conf = _make_arrays(4, conf_value=0.3)  # below 0.5 threshold
        qa = compute_pose_quality(kp, conf)
        assert qa.visible_joint_ratio == pytest.approx(0.0, abs=1e-4)

    def test_all_dropout_frames(self) -> None:
        n = 5
        kp = np.zeros((n, _N_LANDMARKS, 3), dtype=np.float32)
        conf = np.zeros((n, _N_LANDMARKS), dtype=np.float32)
        qa = compute_pose_quality(kp, conf)
        assert qa.consecutive_dropout_ratio == pytest.approx(1.0, abs=1e-4)
        assert qa.avg_confidence == pytest.approx(0.0, abs=1e-4)
        assert qa.feet_visible is False
        assert qa.torso_visible is False

    def test_empty_sequence(self) -> None:
        kp = np.zeros((0, _N_LANDMARKS, 3), dtype=np.float32)
        conf = np.zeros((0, _N_LANDMARKS), dtype=np.float32)
        qa = compute_pose_quality(kp, conf)
        assert qa.consecutive_dropout_ratio == pytest.approx(1.0)
        assert qa.visible_joint_ratio == pytest.approx(0.0)
        assert qa.feet_visible is False
        assert qa.torso_visible is False

    def test_feet_invisible_when_low_confidence(self) -> None:
        kp, conf = _make_arrays(10, conf_value=0.9)
        # Zero out ankle/foot confidence
        foot_indices = [27, 28, 31, 32]
        conf[:, foot_indices] = 0.1  # below threshold
        qa = compute_pose_quality(kp, conf)
        assert qa.feet_visible is False

    def test_torso_invisible_when_low_confidence(self) -> None:
        kp, conf = _make_arrays(10, conf_value=0.9)
        torso_indices = [11, 12, 23, 24]
        conf[:, torso_indices] = 0.1
        qa = compute_pose_quality(kp, conf)
        assert qa.torso_visible is False

    def test_mismatched_shapes_raise(self) -> None:
        kp = np.zeros((5, _N_LANDMARKS, 3), dtype=np.float32)
        conf = np.zeros((6, _N_LANDMARKS), dtype=np.float32)
        with pytest.raises(ValueError, match="same number of frames"):
            compute_pose_quality(kp, conf)

    def test_invalid_keypoint_shape_raises(self) -> None:
        with pytest.raises(ValueError, match="Expected keypoints shape"):
            compute_pose_quality(
                np.zeros((5, 17, 3), dtype=np.float32),
                np.zeros((5, 17), dtype=np.float32),
            )

    def test_ratios_clipped_to_unit_interval(self) -> None:
        kp, conf = _make_arrays(4, conf_value=0.8)
        qa = compute_pose_quality(kp, conf)
        assert 0.0 <= qa.visible_joint_ratio <= 1.0
        assert 0.0 <= qa.consecutive_dropout_ratio <= 1.0
        assert 0.0 <= qa.avg_confidence <= 1.0

    def test_partial_dropout(self) -> None:
        n = 8
        kp, conf = _make_arrays(n, conf_value=0.9)
        # Drop frames 3 and 4
        conf = _dropout_frame(conf, 3)
        conf = _dropout_frame(conf, 4)
        qa = compute_pose_quality(kp, conf)
        assert qa.consecutive_dropout_ratio == pytest.approx(2 / 8, abs=1e-4)
        # avg_confidence should be computed on non-dropout frames only
        assert qa.avg_confidence == pytest.approx(0.9, abs=0.01)
