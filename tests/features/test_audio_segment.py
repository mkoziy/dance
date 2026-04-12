"""Tests for features/audio_segment.py."""

from __future__ import annotations

import numpy as np
import pytest

from dance_dataset_builder.domain.models import Segment
from dance_dataset_builder.features.audio_segment import (
    compute_segment_audio_features,
    slice_segment_audio,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SR = 22050
HOP = 512
N_MELS = 16  # small for tests
HOP_SEC = HOP / SR  # ~0.0232 s per mel frame


def make_segment(
    seg_id: str = "vid0001_seg0000",
    video_id: str = "vid0001",
    time_start: float = 0.0,
    time_end: float = 2.0,
    beat_start: int = 0,
    beat_end: int = 4,
    bpm: float = 120.0,
) -> Segment:
    """Return a minimal Segment for testing."""
    duration = time_end - time_start
    n_beats = beat_end - beat_start
    beat_step = duration / max(n_beats, 1)
    beat_timestamps = [time_start + i * beat_step for i in range(n_beats)]
    return Segment(
        id=seg_id,
        video_id=video_id,
        beat_start=beat_start,
        beat_end=beat_end,
        time_start=time_start,
        time_end=time_end,
        frame_start=0,
        frame_end=50,
        bpm=bpm,
        beat_timestamps=beat_timestamps,
        mel_path="features/audio/vid0001_seg0000.npy",
        pose_raw_path="poses/raw/vid0001_seg0000.npy",
        pose_norm_path="poses/normalized/vid0001_seg0000.npy",
    )


def make_mel(n_frames: int = 200, n_mels: int = N_MELS) -> np.ndarray:
    """Return a synthetic mel spectrogram (dB), shape [n_frames, n_mels]."""
    rng = np.random.default_rng(42)
    # Values in dB range, approximately [-80, 0]
    return (rng.random((n_frames, n_mels)).astype(np.float32) * 80 - 80).astype(np.float32)


def make_onset_envelope(n_frames: int = 200) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.random(n_frames).astype(np.float32)


# ---------------------------------------------------------------------------
# slice_segment_audio — shape tests
# ---------------------------------------------------------------------------


class TestSliceSegmentAudio:
    def test_local_mel_shape(self):
        mel = make_mel(200, N_MELS)
        onset = make_onset_envelope(200)
        seg = make_segment(time_start=0.5, time_end=1.5)
        beats = [0.5, 0.75, 1.0, 1.25, 1.5]

        result = slice_segment_audio(seg, mel, onset, beats, sr=SR, hop_length=HOP)

        local_mel = result["local_mel"]
        assert local_mel.ndim == 2
        assert local_mel.shape[1] == N_MELS
        assert local_mel.shape[0] > 0

    def test_local_onset_same_length_as_mel(self):
        mel = make_mel(200, N_MELS)
        onset = make_onset_envelope(200)
        seg = make_segment(time_start=0.0, time_end=1.0)
        beats = [0.0, 0.5, 1.0]

        result = slice_segment_audio(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert len(result["local_onset"]) == result["local_mel"].shape[0]

    def test_beat_alignment(self):
        """Only beats within [time_start, time_end) should appear."""
        mel = make_mel(300, N_MELS)
        onset = make_onset_envelope(300)
        seg = make_segment(time_start=1.0, time_end=2.0)
        beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]  # 1.0 and 1.5 inside; 2.0 is exclusive

        result = slice_segment_audio(seg, mel, onset, beats, sr=SR, hop_length=HOP)

        local_bt = result["local_beat_times"]
        # Expect 2 beats: at t=1.0 and t=1.5 → relative: 0.0 and 0.5
        assert len(local_bt) == 2
        np.testing.assert_allclose(local_bt, [0.0, 0.5], atol=1e-6)

    def test_mel_start_end_indices_consistent(self):
        mel = make_mel(400, N_MELS)
        onset = make_onset_envelope(400)
        seg = make_segment(time_start=2.0, time_end=3.0)
        beats = [2.0, 2.5, 3.0]

        result = slice_segment_audio(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert result["mel_end"] > result["mel_start"]
        n_frames = result["mel_end"] - result["mel_start"]
        assert result["local_mel"].shape[0] == n_frames

    def test_empty_beat_list(self):
        mel = make_mel(200, N_MELS)
        onset = make_onset_envelope(200)
        seg = make_segment(time_start=0.0, time_end=1.0)

        result = slice_segment_audio(seg, mel, onset, [], sr=SR, hop_length=HOP)
        assert len(result["local_beat_times"]) == 0

    def test_segment_at_audio_boundary(self):
        """Segment ending exactly at last mel frame should not raise."""
        n_frames = 100
        mel = make_mel(n_frames, N_MELS)
        onset = make_onset_envelope(n_frames)
        total_dur = n_frames * HOP_SEC
        seg = make_segment(time_start=total_dur - 1.0, time_end=total_dur)
        beats: list[float] = []

        result = slice_segment_audio(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert result["local_mel"].shape[0] >= 0  # may be zero at boundary

    def test_onset_shorter_than_mel_is_padded(self):
        """Onset envelope shorter than mel should be zero-padded, not raise."""
        mel = make_mel(200, N_MELS)
        onset = make_onset_envelope(50)  # much shorter
        seg = make_segment(time_start=0.0, time_end=2.0)
        beats = [0.5, 1.0, 1.5]

        result = slice_segment_audio(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert len(result["local_onset"]) == result["local_mel"].shape[0]


# ---------------------------------------------------------------------------
# compute_segment_audio_features — aggregate descriptor tests
# ---------------------------------------------------------------------------


class TestComputeSegmentAudioFeatures:
    def _make_inputs(self, n_frames: int = 200, n_mels: int = N_MELS):
        mel = make_mel(n_frames, n_mels)
        onset = make_onset_envelope(n_frames)
        seg = make_segment(time_start=0.0, time_end=2.0)
        beats = [0.0, 0.5, 1.0, 1.5]
        return seg, mel, onset, beats

    def test_returns_dict(self):
        seg, mel, onset, beats = self._make_inputs()
        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert isinstance(feats, dict)

    def test_expected_keys_present(self):
        seg, mel, onset, beats = self._make_inputs()
        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)

        required_keys = {
            "mean_rms_db",
            "mean_energy",
            "onset_density",
            "beat_regularity",
            "tempo_stability",
            "spectral_centroid_mean",
            "spectral_centroid_std",
            "spectral_flux_mean",
            "spectral_flux_std",
            "n_beats",
            "n_mel_frames",
            "duration",
        }
        assert required_keys.issubset(set(feats.keys()))

    def test_all_values_are_finite(self):
        seg, mel, onset, beats = self._make_inputs()
        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        for key, val in feats.items():
            assert np.isfinite(val), f"Feature '{key}' is not finite: {val}"

    def test_duration_matches_segment(self):
        seg, mel, onset, beats = self._make_inputs()
        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert feats["duration"] == pytest.approx(seg.time_end - seg.time_start)

    def test_n_beats_count(self):
        """n_beats should equal the number of beat_timestamps inside the segment."""
        mel = make_mel(200, N_MELS)
        onset = make_onset_envelope(200)
        seg = make_segment(time_start=0.0, time_end=2.0)
        beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]  # 4 inside [0,2), 2.0 is exclusive

        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert feats["n_beats"] == 4.0

    def test_spectral_centroid_normalised_range(self):
        """Spectral centroid should be in [0, 1] when normalised by n_mels-1."""
        seg, mel, onset, beats = self._make_inputs(n_mels=32)
        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert 0.0 <= feats["spectral_centroid_mean"] <= 1.0

    def test_tempo_stability_range(self):
        """Tempo stability should be in (0, 1]."""
        seg, mel, onset, beats = self._make_inputs()
        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert 0.0 < feats["tempo_stability"] <= 1.0

    def test_onset_density_non_negative(self):
        seg, mel, onset, beats = self._make_inputs()
        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert feats["onset_density"] >= 0.0

    def test_zero_mel_gives_finite_features(self):
        """All-zero (silence) mel should not produce NaN or infinite values."""
        mel = np.full((200, N_MELS), -80.0, dtype=np.float32)  # minimum dB
        onset = np.zeros(200, dtype=np.float32)
        seg = make_segment(time_start=0.0, time_end=2.0)
        beats = [0.0, 0.5, 1.0, 1.5]

        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        for key, val in feats.items():
            assert np.isfinite(val), f"Feature '{key}' is not finite for silent mel: {val}"

    def test_single_beat_regularity(self):
        """With 1 beat, regularity=0.0 and stability=1.0."""
        mel = make_mel(200, N_MELS)
        onset = make_onset_envelope(200)
        seg = make_segment(time_start=0.0, time_end=2.0)
        beats = [1.0]  # only 1 beat inside the segment

        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert feats["beat_regularity"] == pytest.approx(0.0)
        assert feats["tempo_stability"] == pytest.approx(1.0)

    def test_no_beats(self):
        """With 0 beats, stability should be 0.0."""
        mel = make_mel(200, N_MELS)
        onset = make_onset_envelope(200)
        seg = make_segment(time_start=0.0, time_end=2.0)
        beats: list[float] = []

        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert feats["n_beats"] == 0.0
        assert feats["tempo_stability"] == pytest.approx(0.0)

    def test_perfect_beat_regularity(self):
        """Evenly spaced beats should give near-zero beat_regularity."""
        mel = make_mel(400, N_MELS)
        onset = make_onset_envelope(400)
        seg = make_segment(time_start=0.0, time_end=4.0)
        # 8 perfectly spaced beats at 0.5 s intervals
        beats = [i * 0.5 for i in range(8)]

        feats = compute_segment_audio_features(
            seg, mel, onset, beats, sr=SR, hop_length=HOP
        )
        assert feats["beat_regularity"] == pytest.approx(0.0, abs=1e-6)
        assert feats["tempo_stability"] == pytest.approx(1.0, abs=1e-3)

    def test_spectral_flux_positive_for_varying_signal(self):
        """A signal with varying mel content should have positive mean flux."""
        rng = np.random.default_rng(99)
        mel = rng.random((200, N_MELS)).astype(np.float32) * 80 - 80
        onset = make_onset_envelope(200)
        seg = make_segment(time_start=0.0, time_end=2.0)
        beats = [0.0, 0.5, 1.0, 1.5]

        feats = compute_segment_audio_features(seg, mel, onset, beats, sr=SR, hop_length=HOP)
        assert feats["spectral_flux_mean"] > 0.0
