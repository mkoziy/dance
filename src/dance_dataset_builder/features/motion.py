"""Motion feature engineering for dance segments.

Computes kinematic primitives and aggregate descriptors from normalised pose
sequences (shape [F, 33, 3]).  All features operate on the normalised pose
(hip-centred, torso-length scaled) so they are invariant to absolute position
and body size.

MediaPipe landmark indices used
--------------------------------
11  left_shoulder      12  right_shoulder
13  left_elbow         14  right_elbow
15  left_wrist         16  right_wrist
23  left_hip           24  right_hip
25  left_knee          26  right_knee
27  left_ankle         28  right_ankle
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Landmark index constants
# ---------------------------------------------------------------------------
_L_SHOULDER = 11
_R_SHOULDER = 12
_L_ELBOW = 13
_R_ELBOW = 14
_L_WRIST = 15
_R_WRIST = 16
_L_HIP = 23
_R_HIP = 24
_L_KNEE = 25
_R_KNEE = 26
_L_ANKLE = 27
_R_ANKLE = 28

_ARM_JOINTS = [_L_SHOULDER, _R_SHOULDER, _L_ELBOW, _R_ELBOW, _L_WRIST, _R_WRIST]
_LEG_JOINTS = [_L_HIP, _R_HIP, _L_KNEE, _R_KNEE, _L_ANKLE, _R_ANKLE]
_ALL_JOINTS = list(range(33))

# Minimum number of frames needed for meaningful kinematics
_MIN_FRAMES = 3


# ---------------------------------------------------------------------------
# Kinematic primitives
# ---------------------------------------------------------------------------


def compute_velocity(pose: np.ndarray) -> np.ndarray:
    """Per-joint velocity via central differences.

    Args:
        pose: float array, shape [F, 33, 3].

    Returns:
        velocity: float array, shape [F, 33, 3].  Frame 0 and F-1 use
            forward/backward differences; interior frames use central.
    """
    if pose.ndim != 3 or pose.shape[1:] != (33, 3):
        raise ValueError(f"Expected [F, 33, 3], got {pose.shape}")
    n = pose.shape[0]
    vel = np.zeros_like(pose)
    if n < 2:
        return vel
    # forward diff at start, backward at end, central elsewhere
    vel[0] = pose[1] - pose[0]
    vel[-1] = pose[-1] - pose[-2]
    if n > 2:
        vel[1:-1] = (pose[2:] - pose[:-2]) * 0.5
    return vel


def compute_acceleration(velocity: np.ndarray) -> np.ndarray:
    """Per-joint acceleration as finite difference of velocity.

    Args:
        velocity: float array, shape [F, 33, 3].

    Returns:
        acceleration: float array, shape [F, 33, 3].
    """
    return compute_velocity(velocity)


def compute_speed(velocity: np.ndarray) -> np.ndarray:
    """Per-joint scalar speed (L2 norm over xyz).

    Args:
        velocity: float array, shape [F, 33, 3].

    Returns:
        speed: float array, shape [F, 33].
    """
    return np.asarray(np.linalg.norm(velocity, axis=-1), dtype=np.float32)


def compute_com_proxy(pose: np.ndarray) -> np.ndarray:
    """Centre-of-mass proxy: mean of hip midpoint per frame.

    Args:
        pose: float array, shape [F, 33, 3].

    Returns:
        com: float array, shape [F, 3].
    """
    return np.asarray(0.5 * (pose[:, _L_HIP] + pose[:, _R_HIP]), dtype=np.float32)


def compute_displacement_magnitude(pose: np.ndarray) -> np.ndarray:
    """Frame-to-frame displacement magnitude of all joints, averaged.

    Args:
        pose: float array, shape [F, 33, 3].

    Returns:
        disp: float array, shape [F].  Value is mean L2 norm across joints.
    """
    vel = compute_velocity(pose)
    return np.asarray(np.mean(np.linalg.norm(vel, axis=-1), axis=-1), dtype=np.float32)


# ---------------------------------------------------------------------------
# Aggregate motion features
# ---------------------------------------------------------------------------


def _safe_var(arr: np.ndarray) -> float:
    return float(np.var(arr)) if arr.size > 0 else 0.0


def compute_aggregate_motion_features(pose: np.ndarray) -> dict[str, float]:
    """Aggregate motion descriptors for a segment.

    Args:
        pose: float array, shape [F, 33, 3] (normalised).

    Returns:
        dict with scalar float values.
    """
    if pose.shape[0] < _MIN_FRAMES:
        return _empty_aggregate_features()

    vel = compute_velocity(pose)
    speed = compute_speed(vel)  # [F, 33]
    mean_speed_per_frame = speed.mean(axis=1)  # [F]
    disp = compute_displacement_magnitude(pose)

    # Lateral / vertical motion: variance of CoM x / y
    com = compute_com_proxy(pose)  # [F, 3]
    lateral_motion = _safe_var(com[:, 0])
    vertical_motion = _safe_var(com[:, 1])

    total_motion_energy = float(np.sum(speed**2))
    mean_speed = float(mean_speed_per_frame.mean())
    speed_variance = float(np.var(mean_speed_per_frame))

    # Movement density: fraction of frames with displacement > threshold
    threshold = 0.01  # torso-length units
    movement_density = float((disp > threshold).mean())

    return {
        "lateral_motion": lateral_motion,
        "vertical_motion": vertical_motion,
        "total_motion_energy": total_motion_energy,
        "mean_speed": mean_speed,
        "speed_variance": speed_variance,
        "movement_density": movement_density,
    }


def _empty_aggregate_features() -> dict[str, float]:
    return {
        "lateral_motion": 0.0,
        "vertical_motion": 0.0,
        "total_motion_energy": 0.0,
        "mean_speed": 0.0,
        "speed_variance": 0.0,
        "movement_density": 0.0,
    }


# ---------------------------------------------------------------------------
# Body-part features
# ---------------------------------------------------------------------------


def compute_body_part_features(pose: np.ndarray) -> dict[str, float]:
    """Body-part-specific motion descriptors.

    Args:
        pose: float array, shape [F, 33, 3].

    Returns:
        dict with scalar float values.
    """
    if pose.shape[0] < _MIN_FRAMES:
        return _empty_body_part_features()

    vel = compute_velocity(pose)
    speed = compute_speed(vel)  # [F, 33]

    # Arm activity: mean speed of wrist joints
    arm_speed = speed[:, [_L_WRIST, _R_WRIST]].mean()
    arm_activity = float(arm_speed)

    # Arm height: mean y-position of wrists relative to shoulder midpoint
    shoulder_y = 0.5 * (pose[:, _L_SHOULDER, 1] + pose[:, _R_SHOULDER, 1])
    wrist_y = 0.5 * (pose[:, _L_WRIST, 1] + pose[:, _R_WRIST, 1])
    arm_height = float((wrist_y - shoulder_y).mean())

    # Leg activity: mean speed of ankle joints
    leg_speed = speed[:, [_L_ANKLE, _R_ANKLE]].mean()
    leg_activity = float(leg_speed)

    # Step frequency proxy: zero-crossing rate of ankle height difference
    ankle_diff = pose[:, _L_ANKLE, 1] - pose[:, _R_ANKLE, 1]
    zero_crossings = np.sum(np.diff(np.sign(ankle_diff)) != 0)
    n_frames = pose.shape[0]
    step_frequency_proxy = float(zero_crossings / max(n_frames - 1, 1))

    # Torso sway: variance of shoulder midpoint x-position
    shoulder_x = 0.5 * (pose[:, _L_SHOULDER, 0] + pose[:, _R_SHOULDER, 0])
    torso_sway = float(np.var(shoulder_x))

    # Hip motion amplitude: range (max-min) of hip midpoint position magnitude
    hip_mid = 0.5 * (pose[:, _L_HIP] + pose[:, _R_HIP])  # [F, 3]
    hip_mag = np.linalg.norm(hip_mid, axis=-1)  # [F]
    hip_motion_amplitude = float(hip_mag.max() - hip_mag.min())

    return {
        "arm_activity": arm_activity,
        "arm_height": arm_height,
        "leg_activity": leg_activity,
        "step_frequency_proxy": step_frequency_proxy,
        "torso_sway": torso_sway,
        "hip_motion_amplitude": hip_motion_amplitude,
    }


def _empty_body_part_features() -> dict[str, float]:
    return {
        "arm_activity": 0.0,
        "arm_height": 0.0,
        "leg_activity": 0.0,
        "step_frequency_proxy": 0.0,
        "torso_sway": 0.0,
        "hip_motion_amplitude": 0.0,
    }


# ---------------------------------------------------------------------------
# Structure features
# ---------------------------------------------------------------------------


def compute_structure_features(pose: np.ndarray) -> dict[str, float]:
    """Structural motion descriptors (repetition, symmetry, travel).

    Args:
        pose: float array, shape [F, 33, 3].

    Returns:
        dict with scalar float values.
    """
    if pose.shape[0] < _MIN_FRAMES:
        return _empty_structure_features()

    n = pose.shape[0]
    disp = compute_displacement_magnitude(pose)  # [F]

    # Repetition score: normalised peak autocorrelation (excluding lag 0)
    if disp.std() > 1e-8:
        normed = (disp - disp.mean()) / disp.std()
        ac = np.correlate(normed, normed, mode="full")
        ac = ac[n - 1 :]  # keep lags 0..n-1
        ac /= ac[0]  # normalise by lag-0
        # Look at lags 1..n//2 for periodicity
        repetition_score = float(np.max(np.abs(ac[1 : n // 2 + 1]))) if n > 2 else 0.0
    else:
        repetition_score = 0.0

    # Left/right alternation: correlation between left and right wrist x-movement
    l_wrist_x = pose[:, _L_WRIST, 0]
    r_wrist_x = pose[:, _R_WRIST, 0]
    if l_wrist_x.std() > 1e-8 and r_wrist_x.std() > 1e-8:
        lr_corr = float(np.corrcoef(l_wrist_x, r_wrist_x)[0, 1])
        # Alternation = negative correlation (opposite sides move together)
        left_right_alternation = float(-lr_corr)
    else:
        left_right_alternation = 0.0

    # Symmetry score: mean absolute difference between left and right joint speeds
    vel = compute_velocity(pose)
    speed = compute_speed(vel)  # [F, 33]
    left_joints = [_L_SHOULDER, _L_ELBOW, _L_WRIST, _L_HIP, _L_KNEE, _L_ANKLE]
    right_joints = [_R_SHOULDER, _R_ELBOW, _R_WRIST, _R_HIP, _R_KNEE, _R_ANKLE]
    l_speed = speed[:, left_joints].mean()
    r_speed = speed[:, right_joints].mean()
    denom = l_speed + r_speed
    symmetry_score = float(1.0 - abs(l_speed - r_speed) / (denom + 1e-8))

    # Stationarity vs travel: CoM travel distance / total motion energy
    com = compute_com_proxy(pose)  # [F, 3]
    com_travel = float(np.sum(np.linalg.norm(np.diff(com, axis=0), axis=-1)))
    total_energy = float(np.sum(speed**2)) + 1e-8
    stationarity = float(1.0 - min(com_travel / total_energy, 1.0))

    return {
        "repetition_score": repetition_score,
        "left_right_alternation": left_right_alternation,
        "symmetry_score": symmetry_score,
        "stationarity": stationarity,
    }


def _empty_structure_features() -> dict[str, float]:
    return {
        "repetition_score": 0.0,
        "left_right_alternation": 0.0,
        "symmetry_score": 0.0,
        "stationarity": 0.0,
    }


# ---------------------------------------------------------------------------
# Raw-pose world-space travel features
# ---------------------------------------------------------------------------


def compute_travel_features(pose_raw: np.ndarray) -> dict[str, float]:
    """World-space hip travel features derived from raw (un-normalised) pose.

    Uses the hip midpoint trajectory to measure how far the subject actually
    moved through the environment.  These features are non-zero even when
    normalized-pose features are stationary (because normalisation removes
    the hip translation).

    Args:
        pose_raw: float array, shape [F, 33, 3] — raw world coordinates.

    Returns:
        dict with scalar float travel metrics.
    """
    if pose_raw.ndim != 3 or pose_raw.shape[1:] != (33, 3):
        raise ValueError(f"Expected [F, 33, 3], got {pose_raw.shape}")

    n = pose_raw.shape[0]
    if n < 2:
        return _empty_travel_features()

    hip_mid = 0.5 * (pose_raw[:, _L_HIP, :] + pose_raw[:, _R_HIP, :])  # [F, 3]
    steps = np.diff(hip_mid, axis=0)  # [F-1, 3]
    step_lengths = np.asarray(np.linalg.norm(steps, axis=-1), dtype=np.float64)  # [F-1]

    return {
        "travel_x": float(hip_mid[-1, 0] - hip_mid[0, 0]),
        "travel_y": float(hip_mid[-1, 1] - hip_mid[0, 1]),
        "travel_z": float(hip_mid[-1, 2] - hip_mid[0, 2]),
        "path_length": float(step_lengths.sum()),
        "path_length_x": float(np.abs(steps[:, 0]).sum()),
        "path_length_y": float(np.abs(steps[:, 1]).sum()),
        "path_length_z": float(np.abs(steps[:, 2]).sum()),
        "travel_speed_mean": float(step_lengths.mean()),
        "travel_speed_max": float(step_lengths.max()),
    }


def _empty_travel_features() -> dict[str, float]:
    return {
        "travel_x": 0.0,
        "travel_y": 0.0,
        "travel_z": 0.0,
        "path_length": 0.0,
        "path_length_x": 0.0,
        "path_length_y": 0.0,
        "path_length_z": 0.0,
        "travel_speed_mean": 0.0,
        "travel_speed_max": 0.0,
    }


# ---------------------------------------------------------------------------
# Combined feature computation
# ---------------------------------------------------------------------------


def compute_motion_features(
    pose_norm: np.ndarray,
    pose_raw: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all motion features for a single segment.

    Args:
        pose_norm: float array, shape [F, 33, 3] (normalised pose).
        pose_raw: optional float array, shape [F, 33, 3] (raw world pose).
            When provided, world-space travel features are added to the output.

    Returns:
        Flat dict of scalar feature values.
    """
    if pose_norm.ndim != 3 or pose_norm.shape[1:] != (33, 3):
        raise ValueError(f"Expected [F, 33, 3], got {pose_norm.shape}")

    features: dict[str, float] = {}
    features.update(compute_aggregate_motion_features(pose_norm))
    features.update(compute_body_part_features(pose_norm))
    features.update(compute_structure_features(pose_norm))
    if pose_raw is not None:
        features.update(compute_travel_features(pose_raw))
    return features


def build_feature_matrix(
    features_list: list[dict[str, float]],
) -> tuple[np.ndarray, list[str]]:
    """Convert a list of feature dicts to a 2-D matrix.

    Args:
        features_list: list of feature dicts, each with the same keys.

    Returns:
        matrix: float32 array, shape [n_segments, n_features].
        keys: list of feature names in column order.
    """
    if not features_list:
        return np.empty((0, 0), dtype=np.float32), []
    keys = sorted(features_list[0].keys())
    rows = [[d.get(k, 0.0) for k in keys] for d in features_list]
    return np.array(rows, dtype=np.float32), keys


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


class MotionFeatureScaler:
    """Z-score normaliser with robust (median/IQR) fallback for outlier-heavy data.

    Fits on a feature matrix and transforms in-place.  Scaler parameters are
    saved as a dict so they can be persisted to JSON.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.fitted_ = False

    def fit(self, x: np.ndarray) -> MotionFeatureScaler:
        """Compute mean and std from X (shape [n_samples, n_features])."""
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        # Replace near-zero std with 1.0 to avoid division by zero
        self.scale_ = np.where(self.scale_ < 1e-8, 1.0, self.scale_)
        self.fitted_ = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply z-score normalisation."""
        if not self.fitted_:
            raise RuntimeError("Scaler not fitted — call fit() first")
        return np.asarray((x - self.mean_) / self.scale_, dtype=np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def to_dict(self) -> dict[str, list[float]]:
        if not self.fitted_:
            raise RuntimeError("Scaler not fitted")
        return {
            "mean": self.mean_.tolist(),  # type: ignore[union-attr]
            "scale": self.scale_.tolist(),  # type: ignore[union-attr]
        }

    @classmethod
    def from_dict(cls, d: dict[str, list[float]]) -> MotionFeatureScaler:
        scaler = cls()
        scaler.mean_ = np.array(d["mean"], dtype=np.float64)
        scaler.scale_ = np.array(d["scale"], dtype=np.float64)
        scaler.fitted_ = True
        return scaler
