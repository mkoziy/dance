"""Unit tests for the alignment utility module."""

from __future__ import annotations

import numpy as np
import pytest

from dance_dataset_builder.utils.alignment import (
    AlignmentGrid,
    build_alignment_grid,
    check_alignment,
    frames_for_beats,
    mel_frames_for_beats,
    seconds_to_frame,
    seconds_to_mel_frame,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SR = 22050
HOP = 512


def make_grid(
    n_frames: int = 30,
    fps: float = 30.0,
    n_beats: int = 8,
    bpm: float = 120.0,
    audio_duration: float | None = None,
) -> AlignmentGrid:
    """Create a synthetic AlignmentGrid for testing."""
    frame_timestamps = np.arange(n_frames, dtype=np.float64) / fps
    beat_interval = 60.0 / bpm
    beat_timestamps = np.arange(n_beats, dtype=np.float64) * beat_interval
    return build_alignment_grid(
        frame_timestamps=frame_timestamps,
        beat_timestamps=beat_timestamps,
        sr=SR,
        hop_length=HOP,
        audio_duration=audio_duration,
    )


# ---------------------------------------------------------------------------
# build_alignment_grid
# ---------------------------------------------------------------------------


class TestBuildAlignmentGrid:
    def test_fps_computed_from_frame_timestamps(self):
        grid = make_grid(n_frames=61, fps=30.0)
        assert abs(grid.fps - 30.0) < 0.5

    def test_mel_timestamps_cover_audio_duration(self):
        duration = 5.0
        grid = make_grid(audio_duration=duration)
        hop_duration = HOP / SR
        # Last mel timestamp should be >= duration
        assert grid.mel_timestamps[-1] >= duration - hop_duration

    def test_mel_timestamps_spacing(self):
        grid = make_grid(audio_duration=2.0)
        hop_duration = HOP / SR
        diffs = np.diff(grid.mel_timestamps)
        assert np.allclose(diffs, hop_duration, atol=1e-9)

    def test_beat_timestamps_preserved(self):
        grid = make_grid(n_beats=4, bpm=120.0)
        expected = np.array([0.0, 0.5, 1.0, 1.5])
        np.testing.assert_allclose(grid.beat_timestamps, expected, atol=1e-9)

    def test_frame_timestamps_preserved(self):
        frame_ts = np.array([0.0, 0.1, 0.2, 0.3])
        beat_ts = np.array([0.0, 0.2])
        grid = build_alignment_grid(frame_ts, beat_ts, SR, HOP, audio_duration=0.4)
        np.testing.assert_array_equal(grid.frame_timestamps, frame_ts)


# ---------------------------------------------------------------------------
# seconds_to_frame
# ---------------------------------------------------------------------------


class TestSecondsToFrame:
    def test_exact_match(self):
        grid = make_grid(n_frames=10, fps=10.0)
        # frame 3 is at t=0.3
        assert seconds_to_frame(grid, 0.3) == 3

    def test_before_first_frame(self):
        grid = make_grid(n_frames=10, fps=10.0)
        assert seconds_to_frame(grid, -1.0) == 0

    def test_after_last_frame(self):
        grid = make_grid(n_frames=10, fps=10.0)
        assert seconds_to_frame(grid, 999.0) == 9

    def test_nearest_frame(self):
        # Frames at 0.0, 1.0, 2.0 — t=0.4 should map to frame 0
        frame_ts = np.array([0.0, 1.0, 2.0])
        beat_ts = np.array([0.0])
        grid = build_alignment_grid(frame_ts, beat_ts, SR, HOP)
        assert seconds_to_frame(grid, 0.4) == 0
        assert seconds_to_frame(grid, 0.6) == 1

    def test_midpoint_rounds_to_earlier(self):
        # At exactly the midpoint between two frames, picks the left one
        frame_ts = np.array([0.0, 1.0])
        beat_ts = np.array([0.0])
        grid = build_alignment_grid(frame_ts, beat_ts, SR, HOP)
        assert seconds_to_frame(grid, 0.5) == 0


# ---------------------------------------------------------------------------
# seconds_to_mel_frame
# ---------------------------------------------------------------------------


class TestSecondsToMelFrame:
    def test_zero_maps_to_zero(self):
        grid = make_grid(audio_duration=2.0)
        assert seconds_to_mel_frame(grid, 0.0) == 0

    def test_exact_hop_boundary(self):
        grid = make_grid(audio_duration=2.0)
        hop_dur = HOP / SR
        # t = hop_dur should map to mel frame 1
        assert seconds_to_mel_frame(grid, hop_dur) == 1

    def test_clamped_to_last(self):
        grid = make_grid(audio_duration=1.0)
        n_mel = len(grid.mel_timestamps)
        assert seconds_to_mel_frame(grid, 9999.0) == n_mel - 1

    def test_negative_clamped_to_zero(self):
        grid = make_grid(audio_duration=1.0)
        assert seconds_to_mel_frame(grid, -5.0) == 0


# ---------------------------------------------------------------------------
# frames_for_beats
# ---------------------------------------------------------------------------


class TestFramesForBeats:
    def test_basic_slice(self):
        # 30 fps, beats at 0.0, 0.5, 1.0, 1.5 (120 bpm)
        grid = make_grid(n_frames=60, fps=30.0, n_beats=4, bpm=120.0)
        s = frames_for_beats(grid, 0, 1)
        # beat 0 at t=0 → frame 0; beat 1 at t=0.5 → frame 15
        assert s.start == 0
        assert s.stop == 15

    def test_returns_slice_type(self):
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0)
        assert isinstance(frames_for_beats(grid, 0, 1), slice)

    def test_beat_end_beyond_last_beat(self):
        # When beat_end >= n_beats, stop should extend to end of video
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0)
        s = frames_for_beats(grid, 0, 4)  # 4 == n_beats
        assert s.stop == 30

    def test_consecutive_segments_are_contiguous(self):
        grid = make_grid(n_frames=60, fps=30.0, n_beats=4, bpm=120.0)
        s0 = frames_for_beats(grid, 0, 1)
        s1 = frames_for_beats(grid, 1, 2)
        assert s1.start == s0.stop

    def test_last_beat_segment(self):
        grid = make_grid(n_frames=60, fps=30.0, n_beats=4, bpm=120.0)
        # Segment from beat 3 to end (beat 4 = out of bounds)
        s = frames_for_beats(grid, 3, 4)
        assert s.start < s.stop


# ---------------------------------------------------------------------------
# mel_frames_for_beats
# ---------------------------------------------------------------------------


class TestMelFramesForBeats:
    def test_returns_slice_type(self):
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0, audio_duration=2.0)
        assert isinstance(mel_frames_for_beats(grid, 0, 1), slice)

    def test_zero_beat_maps_to_zero_mel(self):
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0, audio_duration=2.0)
        s = mel_frames_for_beats(grid, 0, 1)
        assert s.start == 0

    def test_beat_end_beyond_last_beat_extends_to_end(self):
        n_beats = 4
        grid = make_grid(n_frames=30, fps=30.0, n_beats=n_beats, bpm=120.0, audio_duration=2.0)
        s = mel_frames_for_beats(grid, 0, n_beats)
        assert s.stop == len(grid.mel_timestamps)

    def test_consecutive_mel_segments_are_contiguous(self):
        grid = make_grid(n_frames=60, fps=30.0, n_beats=4, bpm=120.0, audio_duration=2.0)
        s0 = mel_frames_for_beats(grid, 0, 1)
        s1 = mel_frames_for_beats(grid, 1, 2)
        assert s1.start == s0.stop

    def test_known_beat_at_half_second(self):
        # beat 1 at t=0.5s → mel frame index ≈ 0.5 / (512/22050)
        grid = make_grid(n_frames=60, fps=30.0, n_beats=4, bpm=120.0, audio_duration=2.0)
        s = mel_frames_for_beats(grid, 0, 1)
        hop_dur = HOP / SR
        expected_stop = round(0.5 / hop_dur)
        assert abs(s.stop - expected_stop) <= 1  # within 1 frame


# ---------------------------------------------------------------------------
# check_alignment
# ---------------------------------------------------------------------------


class TestCheckAlignment:
    def test_ok_when_durations_match(self):
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0, audio_duration=1.0)
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=1.0)
        assert errors == []

    def test_ok_within_tolerance(self):
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0, audio_duration=1.0)
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=1.09)
        assert errors == []

    def test_error_when_durations_mismatch(self):
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0, audio_duration=1.0)
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=2.0)
        assert len(errors) == 1
        assert "differ by" in errors[0]

    def test_error_exactly_at_tolerance_boundary(self):
        # 1.1 - 1.0 in IEEE 754 is ~0.10000000000000009, so it just exceeds tolerance=0.1.
        # The implementation uses strict greater-than, so this is flagged.
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0, audio_duration=1.0)
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=1.1, tolerance=0.1)
        assert len(errors) >= 1

    def test_error_just_over_tolerance(self):
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0, audio_duration=1.0)
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=1.101, tolerance=0.1)
        assert len(errors) >= 1

    def test_empty_frame_timestamps_flagged(self):
        grid = build_alignment_grid(
            frame_timestamps=np.array([]),
            beat_timestamps=np.array([0.0, 0.5]),
            sr=SR,
            hop_length=HOP,
            audio_duration=1.0,
        )
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=1.0)
        assert any("frame timestamps" in e for e in errors)

    def test_empty_beat_timestamps_flagged(self):
        grid = build_alignment_grid(
            frame_timestamps=np.linspace(0, 1, 30),
            beat_timestamps=np.array([]),
            sr=SR,
            hop_length=HOP,
            audio_duration=1.0,
        )
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=1.0)
        assert any("beat timestamps" in e for e in errors)

    def test_custom_tolerance(self):
        grid = make_grid(n_frames=30, fps=30.0, n_beats=4, bpm=120.0, audio_duration=1.0)
        # With tight tolerance of 0.01s, a 0.05s diff should be flagged
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=1.05, tolerance=0.01)
        assert len(errors) >= 1

    def test_multiple_errors_reported(self):
        # Empty frames AND duration mismatch
        grid = build_alignment_grid(
            frame_timestamps=np.array([]),
            beat_timestamps=np.array([]),
            sr=SR,
            hop_length=HOP,
            audio_duration=1.0,
        )
        errors = check_alignment(grid, audio_duration=1.0, pose_duration=5.0)
        assert len(errors) >= 2
