"""Pose extraction from video frames using MediaPipe PoseLandmarker."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from dance_dataset_builder.config.schema import PoseConfig

_N_LANDMARKS = 33

# MediaPipe landmark indices used internally
_LEFT_HIP = 23
_RIGHT_HIP = 24


def get_model_path(config: PoseConfig) -> Path:
    """Return the pose landmarker model path from config or default cache location.

    Raises:
        FileNotFoundError: If no model file is found.
    """
    if config.model_path is not None:
        p = Path(config.model_path)
        if not p.exists():
            raise FileNotFoundError(f"Pose model not found at configured path: {p}")
        return p

    default = Path.home() / ".cache" / "mediapipe" / "pose_landmarker_lite.task"
    if default.exists():
        return default

    raise FileNotFoundError(
        f"No pose model found. Expected at {default}.\n"
        "Download the lite model from:\n"
        "  https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task\n"
        f"and place it at {default}, or set pose.model_path in your config."
    )


class FrameReader:
    """Decode video frames using OpenCV, yielding (index, timestamp_s, rgb_array).

    Args:
        video_path: Path to the video file.
        subsample_factor: Yield only every Nth decoded frame (1 = all frames).
    """

    def __init__(self, video_path: Path, subsample_factor: int = 1) -> None:
        self.video_path = video_path
        self.subsample_factor = max(1, subsample_factor)

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield (yield_index, timestamp_seconds, rgb_frame) tuples."""
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")

        try:
            frame_idx = 0
            yield_idx = 0
            prev_ts_s = -1.0

            while True:
                # Read PTS before cap.read() — position of the frame about to be decoded
                ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                ret, bgr_frame = cap.read()
                if not ret:
                    break

                if frame_idx % self.subsample_factor == 0:
                    # Guard against duplicate / non-monotonic PTS
                    ts_s = ts_ms / 1000.0
                    if prev_ts_s >= 0.0 and ts_s <= prev_ts_s:
                        ts_s = prev_ts_s + 1e-4
                    prev_ts_s = ts_s

                    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                    yield yield_idx, ts_s, rgb
                    yield_idx += 1

                frame_idx += 1
        finally:
            cap.release()

    @property
    def fps(self) -> float:
        """Effective FPS after subsampling."""
        cap = cv2.VideoCapture(str(self.video_path))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        return (raw_fps / self.subsample_factor) if raw_fps > 0 else 0.0

    @property
    def frame_count(self) -> int:
        """Estimated number of frames that will be yielded (may be approximate)."""
        cap = cv2.VideoCapture(str(self.video_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return max(0, (n + self.subsample_factor - 1) // self.subsample_factor)


def extract_pose_sequence(
    video_path: Path,
    config: PoseConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-frame pose landmarks for a video.

    Uses MediaPipe PoseLandmarker in VIDEO mode.  For frames where no pose is
    detected the arrays are filled with zeros.  Short gaps (length <=
    ``config.interpolation_max_gap``) are linearly interpolated; larger gaps
    remain as zeros with zero confidence so downstream QA can flag them.

    Args:
        video_path: Path to the video file.
        config: Pose extraction configuration.

    Returns:
        Tuple of:
        - keypoints:  float32 [F, 33, 3] — world coordinates (x, y, z) in metres
          from ``pose_world_landmarks``
        - confidence: float32 [F, 33]    — visibility score per joint
        - timestamps: float64 [F]        — PTS timestamps in seconds

    Raises:
        FileNotFoundError: If the pose model file cannot be found.
        RuntimeError: If the video cannot be opened.
    """
    import mediapipe as mp

    model_path = get_model_path(config)
    logger.debug("Using pose model: {}", model_path)

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=config.min_detection_confidence,
        min_pose_presence_confidence=config.min_detection_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )

    reader = FrameReader(video_path)
    keypoints_list: list[np.ndarray] = []
    confidence_list: list[np.ndarray] = []
    timestamps_list: list[float] = []
    detected_mask: list[bool] = []

    prev_ts_ms = -1

    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        for _yield_idx, timestamp_s, rgb_frame in reader:
            # VIDEO mode requires monotonically increasing integer milliseconds
            ts_ms = max(int(timestamp_s * 1000), prev_ts_ms + 1)
            prev_ts_ms = ts_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(mp_image, ts_ms)

            timestamps_list.append(timestamp_s)

            if result.pose_world_landmarks:
                wl = result.pose_world_landmarks[0]
                kp = np.array([[lm.x, lm.y, lm.z] for lm in wl], dtype=np.float32)
                conf = np.array(
                    [lm.visibility if lm.visibility is not None else 0.0 for lm in wl],
                    dtype=np.float32,
                )
                keypoints_list.append(kp)
                confidence_list.append(conf)
                detected_mask.append(True)
            else:
                keypoints_list.append(np.zeros((_N_LANDMARKS, 3), dtype=np.float32))
                confidence_list.append(np.zeros(_N_LANDMARKS, dtype=np.float32))
                detected_mask.append(False)

    n_frames = len(timestamps_list)
    n_detected = sum(detected_mask)
    logger.debug(
        "Pose extraction: {} / {} frames detected for {}",
        n_detected,
        n_frames,
        video_path.name,
    )

    if n_frames == 0:
        return (
            np.zeros((0, _N_LANDMARKS, 3), dtype=np.float32),
            np.zeros((0, _N_LANDMARKS), dtype=np.float32),
            np.zeros(0, dtype=np.float64),
        )

    keypoints = np.stack(keypoints_list, axis=0)
    confidence = np.stack(confidence_list, axis=0)
    timestamps = np.array(timestamps_list, dtype=np.float64)

    keypoints, confidence = _interpolate_missing_frames(
        keypoints, confidence, detected_mask, config.interpolation_max_gap
    )

    return keypoints, confidence, timestamps


def _interpolate_missing_frames(
    keypoints: np.ndarray,
    confidence: np.ndarray,
    detected: list[bool],
    max_gap: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate keypoints over short detection gaps.

    Gaps of length <= ``max_gap`` that are bounded by valid frames on both
    sides are interpolated.  Unbounded gaps (at video start/end) and gaps
    longer than ``max_gap`` are left as zeros.

    Args:
        keypoints: [F, 33, 3] float32 array; zero-filled for undetected frames.
        confidence: [F, 33] float32 array; zero-filled for undetected frames.
        detected: Boolean list of length F.
        max_gap: Maximum gap length to interpolate.

    Returns:
        Updated (keypoints, confidence) arrays.
    """
    n = len(detected)
    if n == 0:
        return keypoints, confidence

    kp = keypoints.copy()
    conf = confidence.copy()

    i = 0
    while i < n:
        if not detected[i]:
            gap_start = i
            while i < n and not detected[i]:
                i += 1
            gap_end = i  # exclusive index of first frame after the gap
            gap_len = gap_end - gap_start

            prev_idx = gap_start - 1
            next_idx = gap_end

            if gap_len <= max_gap and prev_idx >= 0 and next_idx < n:
                for j in range(gap_len):
                    alpha = (j + 1) / (gap_len + 1)
                    kp[gap_start + j] = (1.0 - alpha) * kp[prev_idx] + alpha * kp[next_idx]
                    conf[gap_start + j] = (1.0 - alpha) * conf[prev_idx] + alpha * conf[next_idx]
        else:
            i += 1

    return kp, conf
