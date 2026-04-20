"""Tests for features/motion.py — motion feature engineering."""

from __future__ import annotations

import numpy as np
import pytest

from dance_dataset_builder.features.motion import (
    MotionFeatureScaler,
    build_feature_matrix,
    compute_acceleration,
    compute_aggregate_motion_features,
    compute_body_part_features,
    compute_com_proxy,
    compute_displacement_magnitude,
    compute_motion_features,
    compute_speed,
    compute_structure_features,
    compute_travel_features,
    compute_velocity,
)

N_JOINTS = 33
RNG = np.random.default_rng(0)


def make_pose(n_frames: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_frames, N_JOINTS, 3)).astype(np.float32)


def zero_pose(n_frames: int = 10) -> np.ndarray:
    return np.zeros((n_frames, N_JOINTS, 3), dtype=np.float32)


# ---------------------------------------------------------------------------
# compute_velocity
# ---------------------------------------------------------------------------


class TestComputeVelocity:
    def test_output_shape(self):
        pose = make_pose(20)
        vel = compute_velocity(pose)
        assert vel.shape == pose.shape

    def test_single_frame_velocity_is_zero(self):
        pose = make_pose(1)
        vel = compute_velocity(pose)
        assert np.all(vel == 0.0)

    def test_zero_pose_velocity_is_zero(self):
        pose = zero_pose(10)
        vel = compute_velocity(pose)
        np.testing.assert_array_equal(vel, 0.0)

    def test_constant_velocity_gives_finite_acceleration(self):
        # Linear motion: position[t] = t * direction
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        pose = np.zeros((10, N_JOINTS, 3), dtype=np.float32)
        for t in range(10):
            pose[t] = t * direction
        vel = compute_velocity(pose)
        # Central differences should give ~1.0 for interior frames
        assert vel.shape == (10, N_JOINTS, 3)
        np.testing.assert_allclose(vel[1:-1, 0, 0], 1.0, atol=1e-5)

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError):
            compute_velocity(np.zeros((10, 17, 3)))

    def test_two_frames(self):
        pose = np.zeros((2, N_JOINTS, 3), dtype=np.float32)
        pose[1, 0, 0] = 1.0
        vel = compute_velocity(pose)
        assert vel.shape == (2, N_JOINTS, 3)
        assert vel[0, 0, 0] == pytest.approx(1.0)
        assert vel[1, 0, 0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# compute_acceleration
# ---------------------------------------------------------------------------


class TestComputeAcceleration:
    def test_output_shape(self):
        pose = make_pose(15)
        vel = compute_velocity(pose)
        acc = compute_acceleration(vel)
        assert acc.shape == vel.shape

    def test_constant_velocity_gives_zero_acceleration(self):
        # Constant velocity means zero acceleration
        vel = np.ones((10, N_JOINTS, 3), dtype=np.float32)
        acc = compute_acceleration(vel)
        np.testing.assert_allclose(acc[1:-1], 0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# compute_speed
# ---------------------------------------------------------------------------


class TestComputeSpeed:
    def test_output_shape(self):
        vel = np.random.default_rng(1).standard_normal((20, N_JOINTS, 3)).astype(np.float32)
        speed = compute_speed(vel)
        assert speed.shape == (20, N_JOINTS)

    def test_non_negative(self):
        vel = make_pose(10)
        speed = compute_speed(vel)
        assert np.all(speed >= 0.0)

    def test_zero_velocity_gives_zero_speed(self):
        vel = np.zeros((10, N_JOINTS, 3), dtype=np.float32)
        speed = compute_speed(vel)
        np.testing.assert_array_equal(speed, 0.0)


# ---------------------------------------------------------------------------
# compute_com_proxy
# ---------------------------------------------------------------------------


class TestComputeComProxy:
    def test_output_shape(self):
        pose = make_pose(20)
        com = compute_com_proxy(pose)
        assert com.shape == (20, 3)

    def test_com_is_hip_midpoint(self):
        pose = np.zeros((5, N_JOINTS, 3), dtype=np.float32)
        pose[:, 23] = np.array([1.0, 2.0, 3.0])  # left hip
        pose[:, 24] = np.array([3.0, 4.0, 5.0])  # right hip
        com = compute_com_proxy(pose)
        np.testing.assert_allclose(com, [[2.0, 3.0, 4.0]] * 5, atol=1e-6)


# ---------------------------------------------------------------------------
# compute_displacement_magnitude
# ---------------------------------------------------------------------------


class TestComputeDisplacementMagnitude:
    def test_output_shape(self):
        pose = make_pose(20)
        disp = compute_displacement_magnitude(pose)
        assert disp.shape == (20,)

    def test_non_negative(self):
        pose = make_pose(10)
        disp = compute_displacement_magnitude(pose)
        assert np.all(disp >= 0.0)

    def test_zero_pose_gives_zero_displacement(self):
        pose = zero_pose(10)
        disp = compute_displacement_magnitude(pose)
        np.testing.assert_array_equal(disp, 0.0)


# ---------------------------------------------------------------------------
# compute_aggregate_motion_features
# ---------------------------------------------------------------------------


class TestComputeAggregateMotionFeatures:
    def test_expected_keys(self):
        pose = make_pose(30)
        feats = compute_aggregate_motion_features(pose)
        expected = {
            "lateral_motion",
            "vertical_motion",
            "total_motion_energy",
            "mean_speed",
            "speed_variance",
            "movement_density",
        }
        assert set(feats.keys()) == expected

    def test_all_float(self):
        pose = make_pose(30)
        feats = compute_aggregate_motion_features(pose)
        for k, v in feats.items():
            assert isinstance(v, float), f"{k} is not float"

    def test_zero_pose_gives_zero_features(self):
        feats = compute_aggregate_motion_features(zero_pose(10))
        for v in feats.values():
            assert v == pytest.approx(0.0)

    def test_movement_density_in_range(self):
        pose = make_pose(50)
        feats = compute_aggregate_motion_features(pose)
        assert 0.0 <= feats["movement_density"] <= 1.0

    def test_total_motion_energy_positive_for_moving_pose(self):
        pose = make_pose(30, seed=5)
        feats = compute_aggregate_motion_features(pose)
        assert feats["total_motion_energy"] > 0.0

    def test_short_pose_returns_zeros(self):
        pose = make_pose(2)
        feats = compute_aggregate_motion_features(pose)
        # Should return empty zeros dict for < _MIN_FRAMES
        for v in feats.values():
            assert v == pytest.approx(0.0)

    def test_mean_speed_non_negative(self):
        pose = make_pose(40)
        feats = compute_aggregate_motion_features(pose)
        assert feats["mean_speed"] >= 0.0


# ---------------------------------------------------------------------------
# compute_body_part_features
# ---------------------------------------------------------------------------


class TestComputeBodyPartFeatures:
    def test_expected_keys(self):
        pose = make_pose(30)
        feats = compute_body_part_features(pose)
        expected = {
            "arm_activity",
            "arm_height",
            "leg_activity",
            "step_frequency_proxy",
            "torso_sway",
            "hip_motion_amplitude",
        }
        assert set(feats.keys()) == expected

    def test_all_float(self):
        pose = make_pose(30)
        feats = compute_body_part_features(pose)
        for k, v in feats.items():
            assert isinstance(v, float), f"{k} is not float"

    def test_non_negative_activity_fields(self):
        pose = make_pose(30)
        feats = compute_body_part_features(pose)
        assert feats["arm_activity"] >= 0.0
        assert feats["leg_activity"] >= 0.0
        assert feats["torso_sway"] >= 0.0
        assert feats["hip_motion_amplitude"] >= 0.0

    def test_zero_pose_gives_zero_features(self):
        feats = compute_body_part_features(zero_pose(10))
        for v in feats.values():
            assert v == pytest.approx(0.0)

    def test_step_frequency_in_range(self):
        pose = make_pose(60)
        feats = compute_body_part_features(pose)
        assert 0.0 <= feats["step_frequency_proxy"] <= 1.0


# ---------------------------------------------------------------------------
# compute_structure_features
# ---------------------------------------------------------------------------


class TestComputeStructureFeatures:
    def test_expected_keys(self):
        pose = make_pose(30)
        feats = compute_structure_features(pose)
        expected = {
            "repetition_score",
            "left_right_alternation",
            "symmetry_score",
            "stationarity",
        }
        assert set(feats.keys()) == expected

    def test_all_float(self):
        pose = make_pose(30)
        feats = compute_structure_features(pose)
        for k, v in feats.items():
            assert isinstance(v, float), f"{k} is not float"

    def test_symmetry_score_in_range(self):
        pose = make_pose(30)
        feats = compute_structure_features(pose)
        assert 0.0 <= feats["symmetry_score"] <= 1.0

    def test_stationarity_in_range(self):
        pose = make_pose(30)
        feats = compute_structure_features(pose)
        assert 0.0 <= feats["stationarity"] <= 1.0

    def test_repetition_score_non_negative(self):
        pose = make_pose(60)
        feats = compute_structure_features(pose)
        assert feats["repetition_score"] >= 0.0

    def test_zero_pose_returns_known_values(self):
        feats = compute_structure_features(zero_pose(10))
        # All zeros — symmetry_score should still be in [0, 1]
        assert 0.0 <= feats["symmetry_score"] <= 1.0

    def test_periodic_signal_has_high_repetition(self):
        # Create a sinusoidal pose sequence — wrist moves sinusoidally
        n = 60
        pose = np.zeros((n, N_JOINTS, 3), dtype=np.float32)
        t = np.linspace(0, 4 * np.pi, n)
        pose[:, 15, 0] = np.sin(t).astype(np.float32)  # left wrist x oscillates
        feats = compute_structure_features(pose)
        # Periodic signal should have decent repetition score
        assert feats["repetition_score"] > 0.1


# ---------------------------------------------------------------------------
# compute_motion_features (combined)
# ---------------------------------------------------------------------------


class TestComputeMotionFeatures:
    def test_returns_dict(self):
        pose = make_pose(30)
        feats = compute_motion_features(pose)
        assert isinstance(feats, dict)

    def test_all_keys_present(self):
        pose = make_pose(30)
        feats = compute_motion_features(pose)
        expected_keys = {
            "lateral_motion", "vertical_motion", "total_motion_energy",
            "mean_speed", "speed_variance", "movement_density",
            "arm_activity", "arm_height", "leg_activity",
            "step_frequency_proxy", "torso_sway", "hip_motion_amplitude",
            "repetition_score", "left_right_alternation",
            "symmetry_score", "stationarity",
        }
        assert expected_keys.issubset(set(feats.keys()))

    def test_no_nan_values(self):
        pose = make_pose(30)
        feats = compute_motion_features(pose)
        for k, v in feats.items():
            assert not np.isnan(v), f"NaN in feature {k}"

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError):
            compute_motion_features(np.zeros((10, 17, 2)))

    def test_all_float_values(self):
        pose = make_pose(40)
        feats = compute_motion_features(pose)
        for k, v in feats.items():
            assert isinstance(v, float), f"{k} is not float"


# ---------------------------------------------------------------------------
# build_feature_matrix
# ---------------------------------------------------------------------------


class TestBuildFeatureMatrix:
    def test_empty_list_returns_empty_matrix(self):
        matrix, keys = build_feature_matrix([])
        assert matrix.shape == (0, 0)
        assert keys == []

    def test_shape(self):
        poses = [make_pose(20, seed=i) for i in range(5)]
        feats = [compute_motion_features(p) for p in poses]
        matrix, keys = build_feature_matrix(feats)
        assert matrix.shape == (5, len(keys))

    def test_keys_sorted(self):
        pose = make_pose(20)
        feats = [compute_motion_features(pose)]
        _, keys = build_feature_matrix(feats)
        assert keys == sorted(keys)

    def test_no_nan_in_matrix(self):
        poses = [make_pose(20, seed=i) for i in range(10)]
        feats = [compute_motion_features(p) for p in poses]
        matrix, _ = build_feature_matrix(feats)
        assert not np.any(np.isnan(matrix))

    def test_dtype_float32(self):
        poses = [make_pose(20, seed=i) for i in range(3)]
        feats = [compute_motion_features(p) for p in poses]
        matrix, _ = build_feature_matrix(feats)
        assert matrix.dtype == np.float32


# ---------------------------------------------------------------------------
# MotionFeatureScaler
# ---------------------------------------------------------------------------


class TestMotionFeatureScaler:
    def _make_matrix(self, n: int = 20) -> np.ndarray:
        poses = [make_pose(30, seed=i) for i in range(n)]
        feats = [compute_motion_features(p) for p in poses]
        matrix, _ = build_feature_matrix(feats)
        return matrix

    def test_fit_transform_shape_preserved(self):
        matrix = self._make_matrix()
        scaler = MotionFeatureScaler()
        matrix_norm = scaler.fit_transform(matrix)
        assert matrix_norm.shape == matrix.shape

    def test_transformed_mean_near_zero(self):
        matrix = self._make_matrix(50)
        scaler = MotionFeatureScaler()
        matrix_norm = scaler.fit_transform(matrix)
        np.testing.assert_allclose(matrix_norm.mean(axis=0), 0.0, atol=1e-4)

    def test_transformed_std_near_one(self):
        matrix = self._make_matrix(50)
        scaler = MotionFeatureScaler()
        matrix_norm = scaler.fit_transform(matrix)
        # Columns with nonzero variance should have std ~1
        nonzero_std = matrix.std(axis=0) > 1e-8
        if nonzero_std.any():
            np.testing.assert_allclose(matrix_norm[:, nonzero_std].std(axis=0), 1.0, atol=1e-4)

    def test_transform_before_fit_raises(self):
        scaler = MotionFeatureScaler()
        with pytest.raises(RuntimeError):
            scaler.transform(np.zeros((5, 3)))

    def test_to_dict_round_trip(self):
        matrix = self._make_matrix()
        scaler = MotionFeatureScaler()
        scaler.fit(matrix)
        d = scaler.to_dict()
        scaler2 = MotionFeatureScaler.from_dict(d)
        matrix_norm1 = scaler.transform(matrix)
        matrix_norm2 = scaler2.transform(matrix)
        np.testing.assert_allclose(matrix_norm1, matrix_norm2, atol=1e-6)

    def test_to_dict_before_fit_raises(self):
        scaler = MotionFeatureScaler()
        with pytest.raises(RuntimeError):
            scaler.to_dict()

    def test_constant_column_not_nan(self):
        matrix = self._make_matrix(10)
        # Set first column to constant
        matrix[:, 0] = 5.0
        scaler = MotionFeatureScaler()
        matrix_norm = scaler.fit_transform(matrix)
        assert not np.any(np.isnan(matrix_norm))
        # Constant column should become all zeros
        np.testing.assert_allclose(matrix_norm[:, 0], 0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# compute_travel_features
# ---------------------------------------------------------------------------


def make_traveling_raw_pose(
    n_frames: int = 30,
    step_per_frame: float = 0.01,
    axis: int = 0,
) -> np.ndarray:
    """Raw pose where hips advance along one axis each frame (simulating travel)."""
    pose = np.zeros((n_frames, N_JOINTS, 3), dtype=np.float32)
    for f in range(n_frames):
        pose[f, 23, axis] = f * step_per_frame  # left hip
        pose[f, 24, axis] = f * step_per_frame  # right hip
    return pose


class TestComputeTravelFeatures:
    def test_expected_keys(self):
        pose = make_traveling_raw_pose()
        feats = compute_travel_features(pose)
        expected = {
            "travel_x", "travel_y", "travel_z",
            "path_length", "path_length_x", "path_length_y", "path_length_z",
            "travel_speed_mean", "travel_speed_max",
        }
        assert set(feats.keys()) == expected

    def test_all_float(self):
        pose = make_traveling_raw_pose()
        feats = compute_travel_features(pose)
        for k, v in feats.items():
            assert isinstance(v, float), f"{k} is not float"

    def test_zero_pose_gives_zero_travel(self):
        pose = np.zeros((20, N_JOINTS, 3), dtype=np.float32)
        feats = compute_travel_features(pose)
        for v in feats.values():
            assert v == pytest.approx(0.0, abs=1e-7)

    def test_x_travel_matches_hip_displacement(self):
        n = 10
        step = 0.05
        pose = make_traveling_raw_pose(n_frames=n, step_per_frame=step, axis=0)
        feats = compute_travel_features(pose)
        expected_travel_x = (n - 1) * step
        assert feats["travel_x"] == pytest.approx(expected_travel_x, abs=1e-5)

    def test_path_length_equals_sum_of_steps(self):
        n = 10
        step = 0.03
        pose = make_traveling_raw_pose(n_frames=n, step_per_frame=step, axis=0)
        feats = compute_travel_features(pose)
        expected = (n - 1) * step
        assert feats["path_length"] == pytest.approx(expected, abs=1e-5)
        assert feats["path_length_x"] == pytest.approx(expected, abs=1e-5)

    def test_axis_specific_path_length_only_for_active_axis(self):
        pose = make_traveling_raw_pose(n_frames=20, step_per_frame=0.02, axis=0)
        feats = compute_travel_features(pose)
        assert feats["path_length_x"] > 0
        assert feats["path_length_y"] == pytest.approx(0.0, abs=1e-7)
        assert feats["path_length_z"] == pytest.approx(0.0, abs=1e-7)

    def test_signed_displacement_can_be_negative(self):
        n = 15
        step = -0.02
        pose = make_traveling_raw_pose(n_frames=n, step_per_frame=step, axis=1)
        feats = compute_travel_features(pose)
        assert feats["travel_y"] < 0

    def test_travel_speed_mean_positive_for_moving(self):
        pose = make_traveling_raw_pose(n_frames=20, step_per_frame=0.01)
        feats = compute_travel_features(pose)
        assert feats["travel_speed_mean"] > 0

    def test_travel_speed_max_gte_mean(self):
        pose = make_traveling_raw_pose(n_frames=20, step_per_frame=0.01)
        feats = compute_travel_features(pose)
        assert feats["travel_speed_max"] >= feats["travel_speed_mean"]

    def test_single_frame_returns_zero_travel(self):
        pose = np.ones((1, N_JOINTS, 3), dtype=np.float32)
        feats = compute_travel_features(pose)
        for v in feats.values():
            assert v == pytest.approx(0.0, abs=1e-7)

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError):
            compute_travel_features(np.zeros((10, 17, 3)))

    def test_nonzero_when_normalized_pose_is_stationary(self):
        # Simulates a dancer moving: raw pose has hip advancing each frame
        # (non-zero hip offset), while normalized pose would zero-out the hip.
        n = 20
        pose_raw = make_traveling_raw_pose(n_frames=n, step_per_frame=0.05)

        # Build normalized pose: hip midpoint zeroed per frame (body-centered)
        from dance_dataset_builder.pose.normalizer import normalize_pose
        pose_norm = normalize_pose(pose_raw)

        raw_feats = compute_travel_features(pose_raw)
        norm_feats = compute_travel_features(pose_norm)

        # Raw pose shows significant travel
        assert raw_feats["path_length"] > 0.1
        # Normalized pose has hip zeroed per frame → near-zero travel
        assert norm_feats["path_length"] < raw_feats["path_length"]


# ---------------------------------------------------------------------------
# compute_motion_features — with pose_raw
# ---------------------------------------------------------------------------


class TestComputeMotionFeaturesWithRaw:
    def test_without_raw_no_travel_keys(self):
        pose_norm = make_pose(30)
        feats = compute_motion_features(pose_norm)
        assert "path_length" not in feats
        assert "travel_x" not in feats

    def test_with_raw_adds_travel_keys(self):
        pose_norm = make_pose(30)
        pose_raw = make_traveling_raw_pose(n_frames=30, step_per_frame=0.01)
        feats = compute_motion_features(pose_norm, pose_raw=pose_raw)
        assert "path_length" in feats
        assert "travel_x" in feats
        assert "travel_speed_mean" in feats

    def test_with_raw_preserves_normalized_keys(self):
        pose_norm = make_pose(30)
        pose_raw = make_traveling_raw_pose(n_frames=30, step_per_frame=0.01)
        feats = compute_motion_features(pose_norm, pose_raw=pose_raw)
        assert "mean_speed" in feats
        assert "arm_activity" in feats
        assert "stationarity" in feats

    def test_with_raw_all_float(self):
        pose_norm = make_pose(30)
        pose_raw = make_traveling_raw_pose(n_frames=30, step_per_frame=0.01)
        feats = compute_motion_features(pose_norm, pose_raw=pose_raw)
        for k, v in feats.items():
            assert isinstance(v, float), f"{k} is not float"

    def test_with_raw_no_nan(self):
        pose_norm = make_pose(30)
        pose_raw = make_traveling_raw_pose(n_frames=30, step_per_frame=0.02)
        feats = compute_motion_features(pose_norm, pose_raw=pose_raw)
        for k, v in feats.items():
            assert not (v != v), f"NaN in {k}"  # NaN check without math import
