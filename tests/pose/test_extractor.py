"""Tests for pose/extractor.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dance_dataset_builder.config.schema import PoseConfig
from dance_dataset_builder.pose.extractor import (
    FrameReader,
    _interpolate_missing_frames,
    get_model_path,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SAMPLE_VIDEO = FIXTURES_DIR / "sample_10s.mp4"
_DEFAULT_MODEL = Path.home() / ".cache" / "mediapipe" / "pose_landmarker_lite.task"


# ---------------------------------------------------------------------------
# get_model_path
# ---------------------------------------------------------------------------


class TestGetModelPath:
    def test_explicit_path_returned(self, tmp_path: Path) -> None:
        model = tmp_path / "model.task"
        model.touch()
        config = PoseConfig(model_path=str(model))
        assert get_model_path(config) == model

    def test_explicit_path_missing_raises(self, tmp_path: Path) -> None:
        config = PoseConfig(model_path=str(tmp_path / "missing.task"))
        with pytest.raises(FileNotFoundError, match="configured path"):
            get_model_path(config)

    def test_default_cache_path_found(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # Monkeypatch home directory so the default cache resolves to tmp_path
        cache_dir = tmp_path / ".cache" / "mediapipe"
        cache_dir.mkdir(parents=True)
        model = cache_dir / "pose_landmarker_lite.task"
        model.touch()
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        config = PoseConfig()
        result = get_model_path(config)
        assert result == model

    def test_no_model_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        config = PoseConfig()
        with pytest.raises(FileNotFoundError):
            get_model_path(config)


# ---------------------------------------------------------------------------
# _interpolate_missing_frames
# ---------------------------------------------------------------------------


class TestInterpolateMissingFrames:
    def _make_data(self, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
        kp = np.arange(n_frames * 33 * 3, dtype=np.float32).reshape(n_frames, 33, 3)
        conf = np.ones((n_frames, 33), dtype=np.float32) * 0.9
        return kp, conf

    def test_no_missing_frames_unchanged(self) -> None:
        kp, conf = self._make_data(5)
        detected = [True] * 5
        out_kp, out_conf = _interpolate_missing_frames(kp, conf, detected, max_gap=3)
        np.testing.assert_array_equal(out_kp, kp)
        np.testing.assert_array_equal(out_conf, conf)

    def test_short_gap_interpolated(self) -> None:
        n = 5
        kp = np.zeros((n, 33, 3), dtype=np.float32)
        conf = np.zeros((n, 33), dtype=np.float32)
        # Frame 0: kp = 0, frame 4: kp = 4
        kp[0] = 0.0
        kp[4] = 4.0
        conf[0] = 0.8
        conf[4] = 0.8
        detected = [True, False, False, False, True]

        out_kp, out_conf = _interpolate_missing_frames(kp, conf, detected, max_gap=5)

        # Midpoint (frame 2) should be 2.0
        np.testing.assert_allclose(out_kp[2], 2.0, atol=1e-5)

    def test_gap_exceeds_max_stays_zero(self) -> None:
        n = 7
        kp = np.zeros((n, 33, 3), dtype=np.float32)
        conf = np.zeros((n, 33), dtype=np.float32)
        kp[0] = 1.0
        conf[0] = 0.9
        kp[6] = 1.0
        conf[6] = 0.9
        detected = [True, False, False, False, False, False, True]  # gap=5

        out_kp, out_conf = _interpolate_missing_frames(kp, conf, detected, max_gap=3)

        # Gap of 5 > max_gap=3, should remain zero
        np.testing.assert_array_equal(out_kp[1:6], np.zeros((5, 33, 3)))

    def test_gap_at_start_not_interpolated(self) -> None:
        n = 4
        kp = np.zeros((n, 33, 3), dtype=np.float32)
        conf = np.zeros((n, 33), dtype=np.float32)
        kp[3] = 1.0
        conf[3] = 0.9
        detected = [False, False, False, True]

        out_kp, _ = _interpolate_missing_frames(kp, conf, detected, max_gap=5)
        # No prev frame → no interpolation
        np.testing.assert_array_equal(out_kp[:3], np.zeros((3, 33, 3)))

    def test_gap_at_end_not_interpolated(self) -> None:
        n = 4
        kp = np.zeros((n, 33, 3), dtype=np.float32)
        conf = np.zeros((n, 33), dtype=np.float32)
        kp[0] = 1.0
        conf[0] = 0.9
        detected = [True, False, False, False]

        out_kp, _ = _interpolate_missing_frames(kp, conf, detected, max_gap=5)
        np.testing.assert_array_equal(out_kp[1:], np.zeros((3, 33, 3)))

    def test_empty_sequence_no_error(self) -> None:
        kp = np.zeros((0, 33, 3), dtype=np.float32)
        conf = np.zeros((0, 33), dtype=np.float32)
        out_kp, out_conf = _interpolate_missing_frames(kp, conf, [], max_gap=3)
        assert out_kp.shape == (0, 33, 3)

    def test_does_not_modify_original(self) -> None:
        kp, conf = self._make_data(5)
        kp_copy = kp.copy()
        detected = [True, False, True, True, True]
        _interpolate_missing_frames(kp, conf, detected, max_gap=3)
        np.testing.assert_array_equal(kp, kp_copy)


# ---------------------------------------------------------------------------
# FrameReader
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SAMPLE_VIDEO.exists(), reason="fixture video not present")
class TestFrameReaderIntegration:
    # FrameReader uses OpenCV only — no model required
    def test_yields_rgb_frames(self) -> None:
        reader = FrameReader(SAMPLE_VIDEO)
        first = next(iter(reader))
        idx, ts, frame = first
        assert idx == 0
        assert ts >= 0.0
        assert frame.ndim == 3
        assert frame.shape[2] == 3  # RGB

    def test_frame_count_positive(self) -> None:
        reader = FrameReader(SAMPLE_VIDEO)
        assert reader.frame_count > 0

    def test_fps_positive(self) -> None:
        reader = FrameReader(SAMPLE_VIDEO)
        assert reader.fps > 0.0

    def test_subsample_yields_fewer_frames(self) -> None:
        reader_all = FrameReader(SAMPLE_VIDEO, subsample_factor=1)
        reader_half = FrameReader(SAMPLE_VIDEO, subsample_factor=2)
        all_frames = list(reader_all)
        half_frames = list(reader_half)
        assert len(half_frames) <= len(all_frames) // 2 + 1

    def test_timestamps_monotonically_increasing(self) -> None:
        reader = FrameReader(SAMPLE_VIDEO)
        timestamps = [ts for _, ts, _ in reader]
        for i in range(1, len(timestamps)):
            assert timestamps[i] > timestamps[i - 1], f"Non-monotonic at index {i}"

    def test_invalid_path_raises(self) -> None:
        reader = FrameReader(Path("/nonexistent/video.mp4"))
        with pytest.raises(RuntimeError, match="Could not open"):
            next(iter(reader))
