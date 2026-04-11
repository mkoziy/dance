"""Tests for pose/normalizer.py."""

from __future__ import annotations

import numpy as np
import pytest

from dance_dataset_builder.pose.normalizer import _compute_torso_length, normalize_pose

_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP = 23
_RIGHT_HIP = 24


def _make_pose(n_frames: int = 4) -> np.ndarray:
    """Create a synthetic pose with known geometry.

    Hip midpoint at (1, 1, 1), shoulders 2 metres above hips.
    """
    pose = np.zeros((n_frames, 33, 3), dtype=np.float32)

    # Place hips at a known offset from origin
    pose[:, _LEFT_HIP] = [0.9, 1.0, 1.0]
    pose[:, _RIGHT_HIP] = [1.1, 1.0, 1.0]

    # Place shoulders 2 metres above hips
    pose[:, _LEFT_SHOULDER] = [0.9, 3.0, 1.0]
    pose[:, _RIGHT_SHOULDER] = [1.1, 3.0, 1.0]

    # Put something at the nose
    pose[:, 0] = [1.0, 4.0, 1.0]
    return pose


class TestNormalizePose:
    def test_output_shape(self) -> None:
        raw = _make_pose(6)
        out = normalize_pose(raw)
        assert out.shape == (6, 33, 3)

    def test_hip_midpoint_at_origin(self) -> None:
        raw = _make_pose(4)
        out = normalize_pose(raw)
        for f in range(4):
            hip_mid = 0.5 * (out[f, _LEFT_HIP] + out[f, _RIGHT_HIP])
            np.testing.assert_allclose(hip_mid, [0, 0, 0], atol=1e-5)

    def test_torso_length_equals_one(self) -> None:
        raw = _make_pose(4)
        out = normalize_pose(raw)
        for f in range(4):
            tl = _compute_torso_length(out[f])
            assert abs(tl - 1.0) < 1e-5

    def test_z_axis_preserved_proportionally(self) -> None:
        """z coordinate should scale identically to x and y."""
        raw = _make_pose(2)
        raw[:, 0, 2] = 5.0  # nose at z=5
        out = normalize_pose(raw)
        # z should be scaled by the same factor as x/y
        # After normalisation torso length == 1; verify z is not zeroed
        assert out[0, 0, 2] != 0.0

    def test_scale_invariance(self) -> None:
        """Scaling the raw pose by a constant should not change the normalised output."""
        raw = _make_pose(3)
        raw_scaled = raw * 2.0
        out1 = normalize_pose(raw)
        out2 = normalize_pose(raw_scaled.astype(np.float32))
        np.testing.assert_allclose(out1, out2, atol=1e-5)

    def test_all_zero_frame_stays_zero(self) -> None:
        """Dropout frames (all zeros) should remain zero — no NaN from division."""
        raw = np.zeros((1, 33, 3), dtype=np.float32)
        out = normalize_pose(raw)
        assert np.all(out == 0.0)
        assert not np.any(np.isnan(out))

    def test_does_not_modify_input(self) -> None:
        raw = _make_pose(2)
        raw_copy = raw.copy()
        normalize_pose(raw)
        np.testing.assert_array_equal(raw, raw_copy)

    def test_invalid_shape_raises(self) -> None:
        with pytest.raises(ValueError, match="Expected shape"):
            normalize_pose(np.zeros((4, 17, 3), dtype=np.float32))

    def test_invalid_ndim_raises(self) -> None:
        with pytest.raises(ValueError):
            normalize_pose(np.zeros((33, 3), dtype=np.float32))

    def test_single_frame(self) -> None:
        raw = _make_pose(1)
        out = normalize_pose(raw)
        assert out.shape == (1, 33, 3)
        hip_mid = 0.5 * (out[0, _LEFT_HIP] + out[0, _RIGHT_HIP])
        np.testing.assert_allclose(hip_mid, [0, 0, 0], atol=1e-5)
