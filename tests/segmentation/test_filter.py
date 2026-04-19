"""Unit tests for segmentation.filter — filter_segment quality gate."""

from __future__ import annotations

import numpy as np

from dance_dataset_builder.config.schema import SegmentationConfig
from dance_dataset_builder.domain.models import AudioFeatures, PoseSequence, Segment
from dance_dataset_builder.segmentation.filter import filter_segment
from dance_dataset_builder.segmentation.segmenter import (
    build_alignment_grid_for_video,
    segment_video,
)

SR = 22050
HOP = 512
N_JOINTS = 33


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_config(
    phrase_detection_fallback_bars: int = 4,
    stride_phrases: int = 1,
    min_mel_energy_db: float = -40.0,
    min_motion_activity: float = 0.02,
    min_duration: float = 1.0,
    min_visible_joint_ratio: float = 0.7,
) -> SegmentationConfig:
    return SegmentationConfig(
        phrase_detection_fallback_bars=phrase_detection_fallback_bars,
        stride_phrases=stride_phrases,
        min_mel_energy_db=min_mel_energy_db,
        min_motion_activity=min_motion_activity,
        min_duration=min_duration,
        min_visible_joint_ratio=min_visible_joint_ratio,
    )


def make_audio_features(
    video_id: str = "vid0001",
    bpm: float = 120.0,
    n_beats: int = 16,
    duration: float = 8.0,
) -> AudioFeatures:
    beat_interval = 60.0 / bpm
    beat_timestamps = [i * beat_interval for i in range(n_beats)]
    return AudioFeatures(
        video_id=video_id,
        sample_rate=SR,
        duration=duration,
        bpm=bpm,
        beat_timestamps=beat_timestamps,
        mel_path="dummy.npy",
    )


def make_pose_sequence(
    video_id: str = "vid0001",
    n_frames: int = 240,
    fps: float = 30.0,
    duration: float = 8.0,
) -> PoseSequence:
    frame_timestamps = [i / fps for i in range(n_frames)]
    return PoseSequence(
        video_id=video_id,
        fps=fps,
        n_frames=n_frames,
        frame_timestamps=frame_timestamps,
        raw_path="poses/raw/vid0001.npy",
        norm_path="poses/normalized/vid0001.npy",
    )


def make_segment(
    frame_start: int = 0,
    frame_end: int = 60,
    time_start: float = 0.0,
    time_end: float = 4.0,
    video_id: str = "vid0001",
    beat_start: int = 0,
    beat_end: int = 8,
    bpm: float = 120.0,
) -> Segment:
    beat_interval = 60.0 / bpm
    return Segment(
        id=f"{video_id}_seg0000",
        video_id=video_id,
        beat_start=beat_start,
        beat_end=beat_end,
        time_start=time_start,
        time_end=time_end,
        frame_start=frame_start,
        frame_end=frame_end,
        bpm=bpm,
        beat_timestamps=[i * beat_interval for i in range(beat_start, beat_end)],
        mel_path="",
        pose_raw_path="",
        pose_norm_path="",
    )


def make_visible_pose(n_frames: int, n_joints: int = N_JOINTS) -> np.ndarray:
    """All frames have non-zero pose data (fully visible)."""
    rng = np.random.default_rng(0)
    return rng.standard_normal((n_frames, n_joints, 3)).astype(np.float32)


def make_static_pose(n_frames: int, n_joints: int = N_JOINTS) -> np.ndarray:
    """All frames are visible but identical, so activity is zero."""
    frame = np.ones((1, n_joints, 3), dtype=np.float32)
    return np.repeat(frame, n_frames, axis=0)


def make_moving_pose(
    n_frames: int,
    n_joints: int = N_JOINTS,
    step: float = 0.05,
) -> np.ndarray:
    """Visible pose with a controlled per-frame displacement."""
    frame_offsets = np.arange(n_frames, dtype=np.float32).reshape(n_frames, 1, 1)
    pose = np.ones((n_frames, n_joints, 3), dtype=np.float32)
    pose[:, :, 0] += frame_offsets[:, :, 0] * step
    return pose


def make_dropout_pose(n_frames: int, n_joints: int = N_JOINTS, ratio: float = 0.0) -> np.ndarray:
    """Fraction `ratio` of frames are zero-filled (dropout)."""
    pose = make_visible_pose(n_frames, n_joints)
    n_dropout = int(n_frames * ratio)
    pose[:n_dropout] = 0.0
    return pose


# ---------------------------------------------------------------------------
# Duration check
# ---------------------------------------------------------------------------


class TestFilterDuration:
    def test_passes_when_duration_above_min(self):
        cfg = make_config(min_duration=1.0)
        seg = make_segment(time_start=0.0, time_end=4.0)
        pose = make_visible_pose(60)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is True

    def test_rejects_when_duration_below_min(self):
        cfg = make_config(min_duration=5.0)
        seg = make_segment(time_start=0.0, time_end=2.0)
        pose = make_visible_pose(60)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is False

    def test_passes_at_exact_min_duration(self):
        # duration == min_duration: filter uses strict <, so equal duration passes
        cfg = make_config(min_duration=2.0)
        seg = make_segment(time_start=0.0, time_end=2.0)
        pose = make_visible_pose(60)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is True


# ---------------------------------------------------------------------------
# Frame range check
# ---------------------------------------------------------------------------


class TestFilterFrameRange:
    def test_rejects_empty_frame_range(self):
        cfg = make_config()
        # frame_start == frame_end
        seg = make_segment(frame_start=10, frame_end=10)
        pose = make_visible_pose(60)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is False

    def test_rejects_inverted_frame_range(self):
        cfg = make_config()
        seg = make_segment(frame_start=20, frame_end=10)
        pose = make_visible_pose(60)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is False

    def test_passes_valid_frame_range(self):
        cfg = make_config()
        seg = make_segment(frame_start=0, frame_end=60)
        pose = make_visible_pose(120)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is True


# ---------------------------------------------------------------------------
# Bounds clamp against actual pose array length
# ---------------------------------------------------------------------------


class TestFilterBoundsClamp:
    def test_rejects_when_frame_start_beyond_pose_array(self):
        cfg = make_config()
        # pose array only has 30 frames, but segment starts at frame 40
        seg = make_segment(frame_start=40, frame_end=60)
        pose = make_visible_pose(30)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is False

    def test_passes_when_frame_range_partially_within_pose_array(self):
        # frame_end beyond pose length but frame_start within — should clamp and pass
        cfg = make_config(min_visible_joint_ratio=0.0)
        seg = make_segment(frame_start=0, frame_end=100)
        pose = make_visible_pose(30)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        # After clamping actual_end = 30, slice has 30 frames — non-zero, should pass
        assert filter_segment(seg, grid, pose, cfg) is True


# ---------------------------------------------------------------------------
# Visible joint ratio (dancer visibility) check
# ---------------------------------------------------------------------------


class TestFilterVisibility:
    def test_passes_when_all_frames_visible(self):
        cfg = make_config(min_visible_joint_ratio=0.7)
        seg = make_segment(frame_start=0, frame_end=60)
        pose = make_visible_pose(60)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is True

    def test_rejects_when_too_many_dropout_frames(self):
        # 90% of frames are zero (dropout) → visible ratio 0.1 < 0.7
        cfg = make_config(min_visible_joint_ratio=0.7)
        seg = make_segment(frame_start=0, frame_end=100)
        pose = make_dropout_pose(100, ratio=0.9)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is False


# ---------------------------------------------------------------------------
# Mel energy and motion activity checks
# ---------------------------------------------------------------------------


class TestFilterEnergyAndMotion:
    def test_rejects_when_mean_mel_energy_below_threshold(self):
        cfg = make_config(min_mel_energy_db=-20.0, min_motion_activity=0.01)
        seg = make_segment(time_start=0.0, time_end=4.0, frame_start=0, frame_end=120)
        pose = make_moving_pose(120, step=0.05)
        mel = np.full((200, 80), -60.0, dtype=np.float32)
        af = make_audio_features()
        ps = make_pose_sequence(n_frames=240)
        grid = build_alignment_grid_for_video(af, ps)

        assert filter_segment(seg, grid, pose, cfg, mel_array=mel, sr=SR, hop_length=HOP) is False

    def test_rejects_when_pose_is_static_despite_high_mel_energy(self):
        cfg = make_config(min_mel_energy_db=-40.0, min_motion_activity=0.02)
        seg = make_segment(time_start=0.0, time_end=4.0, frame_start=0, frame_end=120)
        pose = make_static_pose(120)
        mel = np.full((200, 80), -10.0, dtype=np.float32)
        af = make_audio_features()
        ps = make_pose_sequence(n_frames=240)
        grid = build_alignment_grid_for_video(af, ps)

        assert filter_segment(seg, grid, pose, cfg, mel_array=mel, sr=SR, hop_length=HOP) is False

    def test_mel_array_none_skips_energy_gate_for_backward_compat(self):
        cfg = make_config(min_mel_energy_db=10.0, min_motion_activity=0.01)
        seg = make_segment(time_start=0.0, time_end=4.0, frame_start=0, frame_end=120)
        pose = make_moving_pose(120, step=0.05)
        af = make_audio_features()
        ps = make_pose_sequence(n_frames=240)
        grid = build_alignment_grid_for_video(af, ps)

        assert filter_segment(seg, grid, pose, cfg, mel_array=None, sr=SR, hop_length=HOP) is True

    def test_passes_when_high_percentile_mel_energy_exceeds_threshold(self):
        cfg = make_config(min_mel_energy_db=-40.0, min_motion_activity=0.01)
        seg = make_segment(time_start=0.0, time_end=4.0, frame_start=0, frame_end=120)
        pose = make_moving_pose(120, step=0.05)
        mel = np.full((200, 80), -80.0, dtype=np.float32)
        mel[:, :8] = -20.0
        af = make_audio_features()
        ps = make_pose_sequence(n_frames=240)
        grid = build_alignment_grid_for_video(af, ps)

        assert filter_segment(seg, grid, pose, cfg, mel_array=mel, sr=SR, hop_length=HOP) is True

    def test_passes_at_threshold_when_just_above(self):
        # 71% visible frames should pass a 0.7 threshold
        cfg = make_config(min_visible_joint_ratio=0.7)
        n = 100
        seg = make_segment(frame_start=0, frame_end=n)
        pose = make_dropout_pose(n, ratio=0.29)  # 29% dropout → 71% visible
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is True

    def test_passes_at_exact_threshold(self):
        # Exactly 70% visible — filter uses strict <, so equal threshold passes
        cfg = make_config(min_visible_joint_ratio=0.7)
        n = 10
        seg = make_segment(frame_start=0, frame_end=n)
        pose = make_dropout_pose(n, ratio=0.3)  # 30% dropout → 70% visible
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is True

    def test_passes_with_zero_threshold(self):
        # Any non-empty segment passes when threshold is 0.0
        cfg = make_config(min_visible_joint_ratio=0.0)
        seg = make_segment(frame_start=0, frame_end=10)
        pose = make_dropout_pose(10, ratio=0.99)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        # Even with 99% dropout the 1 visible frame still passes ratio >= 0.0
        assert filter_segment(seg, grid, pose, cfg) is True

    def test_rejects_all_zero_pose(self):
        # Completely zero pose array (100% dropout)
        cfg = make_config(min_visible_joint_ratio=0.7)
        n = 30
        seg = make_segment(frame_start=0, frame_end=n)
        pose = np.zeros((n, N_JOINTS, 3), dtype=np.float32)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert filter_segment(seg, grid, pose, cfg) is False


# ---------------------------------------------------------------------------
# Round-trip: segment_video → filter_segment
# ---------------------------------------------------------------------------


class TestFilterIntegration:
    def test_filter_keeps_valid_segments_from_segment_video(self):
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        ps = make_pose_sequence(n_frames=240, fps=30.0, duration=8.0)
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        pose = make_visible_pose(240)
        cfg = make_config()
        kept = [s for s in segs if filter_segment(s, grid, pose, cfg)]
        assert len(kept) == 2

    def test_filter_drops_all_segments_on_zero_pose(self):
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        ps = make_pose_sequence(n_frames=240, fps=30.0, duration=8.0)
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        pose = np.zeros((240, N_JOINTS, 3), dtype=np.float32)
        cfg = make_config(min_visible_joint_ratio=0.7)
        kept = [s for s in segs if filter_segment(s, grid, pose, cfg)]
        assert len(kept) == 0
