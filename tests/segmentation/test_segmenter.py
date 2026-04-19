"""Unit tests for the segmentation.segmenter module."""

from __future__ import annotations

import numpy as np
import pytest

from dance_dataset_builder.domain.models import AudioFeatures, PoseSequence
from dance_dataset_builder.segmentation.segmenter import (
    build_alignment_grid_for_video,
    segment_video_by_phrases,
    segment_video,
)
from dance_dataset_builder.utils.alignment import AlignmentGrid

SR = 22050
HOP = 512


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_audio_features(
    video_id: str = "vid0001",
    bpm: float = 120.0,
    n_beats: int = 16,
    duration: float = 8.0,
    sample_rate: int = SR,
    downbeat_timestamps: list[float] | None = None,
    bars_per_phrase: int = 4,
) -> AudioFeatures:
    beat_interval = 60.0 / bpm
    beat_timestamps = [i * beat_interval for i in range(n_beats)]
    return AudioFeatures(
        video_id=video_id,
        sample_rate=sample_rate,
        duration=duration,
        bpm=bpm,
        beat_timestamps=beat_timestamps,
        downbeat_timestamps=downbeat_timestamps or [],
        bars_per_phrase=bars_per_phrase,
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


# ---------------------------------------------------------------------------
# build_alignment_grid_for_video
# ---------------------------------------------------------------------------


class TestBuildAlignmentGridForVideo:
    def test_returns_alignment_grid(self):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert isinstance(grid, AlignmentGrid)

    def test_beat_timestamps_match_audio_features(self):
        af = make_audio_features(bpm=120.0, n_beats=8)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        expected = np.array(af.beat_timestamps)
        np.testing.assert_allclose(grid.beat_timestamps, expected, atol=1e-9)

    def test_frame_timestamps_match_pose_sequence(self):
        af = make_audio_features()
        ps = make_pose_sequence(n_frames=10, fps=10.0)
        grid = build_alignment_grid_for_video(af, ps)
        expected = np.arange(10) / 10.0
        np.testing.assert_allclose(grid.frame_timestamps, expected, atol=1e-9)

    def test_sample_rate_preserved(self):
        af = make_audio_features(sample_rate=SR)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert grid.sample_rate == SR

    def test_hop_length_default(self):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        assert grid.hop_length == 512

    def test_custom_hop_length(self):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps, hop_length=256)
        assert grid.hop_length == 256

    def test_mel_timestamps_cover_audio_duration(self):
        af = make_audio_features(duration=5.0)
        ps = make_pose_sequence(duration=5.0, n_frames=150)
        grid = build_alignment_grid_for_video(af, ps)
        hop_dur = HOP / SR
        assert grid.mel_timestamps[-1] >= 5.0 - hop_dur


# ---------------------------------------------------------------------------
# segment_video — basic segmentation logic
# ---------------------------------------------------------------------------


class TestSegmentVideo:
    def test_returns_list_of_segments(self):
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        ps = make_pose_sequence(n_frames=240, fps=30.0)
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert isinstance(segs, list)
        assert len(segs) > 0

    def test_segment_count_no_overlap(self):
        # 16 beats, 8 beats per segment, stride=8 → 2 segments
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        ps = make_pose_sequence(n_frames=240, fps=30.0)
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert len(segs) == 2

    def test_segment_count_sliding_window(self):
        # 16 beats, 8 beats per segment, stride=4 → windows start at 0, 4, 8 → 3 segs
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        ps = make_pose_sequence(n_frames=240, fps=30.0)
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=4)
        assert len(segs) == 3

    def test_segment_ids_formatted_correctly(self):
        af = make_audio_features(bpm=120.0, n_beats=16)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert segs[0].id == "vid0001_seg0000"
        assert segs[1].id == "vid0001_seg0001"

    def test_segment_video_id_matches(self):
        af = make_audio_features(video_id="myvid", bpm=120.0, n_beats=8)
        ps = make_pose_sequence(video_id="myvid")
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "myvid", beats_per_segment=8, stride=8)
        assert all(s.video_id == "myvid" for s in segs)

    def test_beat_indices_correct(self):
        af = make_audio_features(bpm=120.0, n_beats=16)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert segs[0].beat_start == 0
        assert segs[0].beat_end == 8
        assert segs[1].beat_start == 8
        assert segs[1].beat_end == 16

    def test_time_start_matches_beat_timestamp(self):
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        # BPM=120 → 0.5s per beat; first segment starts at t=0.0
        assert abs(segs[0].time_start - 0.0) < 1e-9
        # Second segment starts at beat 8 = 4.0s
        assert abs(segs[1].time_start - 4.0) < 1e-6

    def test_bpm_propagated(self):
        af = make_audio_features(bpm=130.0, n_beats=8)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert segs[0].bpm == pytest.approx(130.0)

    def test_beat_timestamps_in_segment(self):
        af = make_audio_features(bpm=120.0, n_beats=8, duration=4.0)
        ps = make_pose_sequence(n_frames=120, fps=30.0, duration=4.0)
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert len(segs) == 1
        # 8 beat timestamps stored in the segment
        assert len(segs[0].beat_timestamps) == 8

    def test_frame_indices_non_negative(self):
        af = make_audio_features(bpm=120.0, n_beats=16)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        for seg in segs:
            assert seg.frame_start >= 0
            assert seg.frame_end > seg.frame_start

    def test_paths_empty_strings(self):
        # mel_path, pose_raw_path, pose_norm_path should be empty (filled by stage 08)
        af = make_audio_features(bpm=120.0, n_beats=8)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert segs[0].mel_path == ""
        assert segs[0].pose_raw_path == ""
        assert segs[0].pose_norm_path == ""

    def test_zero_segments_when_too_few_beats(self):
        # Only 4 beats but we need 8 per segment → 0 segments
        af = make_audio_features(bpm=120.0, n_beats=4, duration=2.0)
        ps = make_pose_sequence(n_frames=60, fps=30.0, duration=2.0)
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert len(segs) == 0

    def test_stride_1_produces_many_segments(self):
        # 16 beats, 8 per window, stride=1 → windows at 0..8, 1..9, ..., 8..16 = 9
        af = make_audio_features(bpm=120.0, n_beats=16)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=1)
        assert len(segs) == 9

    def test_no_overlap_segments_cover_video(self):
        # Non-overlapping: last segment's beat_end should equal n_beats
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        segs = segment_video(grid, af, "vid0001", beats_per_segment=8, stride=8)
        assert segs[-1].beat_end == 16


class TestSegmentVideoByPhrases:
    def test_phrase_segments_start_on_downbeats(self):
        af = make_audio_features(
            bpm=120.0,
            n_beats=32,
            duration=16.0,
            downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
            bars_per_phrase=4,
        )
        ps = make_pose_sequence(n_frames=480, fps=30.0, duration=16.0)
        grid = build_alignment_grid_for_video(af, ps)

        segs = segment_video_by_phrases(grid, af, "vid0001", stride_phrases=1)

        assert [seg.time_start for seg in segs] == pytest.approx([0.0, 8.0])
        assert [seg.beat_start for seg in segs] == [0, 16]
        assert [seg.bars_per_phrase for seg in segs] == [4, 4]

    def test_stride_phrases_two_produces_half_phrase_overlap(self):
        af = make_audio_features(
            bpm=120.0,
            n_beats=32,
            duration=16.0,
            downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
            bars_per_phrase=4,
        )
        ps = make_pose_sequence(n_frames=480, fps=30.0, duration=16.0)
        grid = build_alignment_grid_for_video(af, ps)

        segs = segment_video_by_phrases(grid, af, "vid0001", stride_phrases=2)

        assert [seg.time_start for seg in segs] == pytest.approx([0.0, 4.0, 8.0])
        assert [seg.beat_start for seg in segs] == [0, 8, 16]
        assert [seg.beat_end for seg in segs] == [16, 24, 32]

    def test_empty_downbeats_falls_back_to_first_beat(self):
        af = make_audio_features(
            bpm=120.0,
            n_beats=16,
            duration=8.0,
            downbeat_timestamps=[],
            bars_per_phrase=4,
        )
        ps = make_pose_sequence(n_frames=240, fps=30.0, duration=8.0)
        grid = build_alignment_grid_for_video(af, ps)

        segs = segment_video_by_phrases(grid, af, "vid0001", stride_phrases=1)

        assert len(segs) == 1
        assert segs[0].beat_start == 0
        assert segs[0].time_start == pytest.approx(0.0)
        assert segs[0].time_end == pytest.approx(8.0)
