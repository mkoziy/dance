"""Tests for audio/features.py — mel spectrogram and beat feature computation."""

from __future__ import annotations

import numpy as np
import pytest

from dance_dataset_builder.audio.features import (
    compute_beat_features,
    compute_mel_spectrogram,
    compute_onset_features,
)

SR = 22050
HOP = 512


def _sine_wave(freq: float = 440.0, duration: float = 5.0, sr: int = SR) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def _click_track(bpm: float = 120.0, duration: float = 10.0, sr: int = SR) -> np.ndarray:
    """Synthesise a click track at *bpm* beats per minute."""
    n_samples = int(sr * duration)
    audio = np.zeros(n_samples, dtype=np.float32)
    beat_period = sr * 60.0 / bpm
    idx = 0.0
    while int(idx) < n_samples:
        pos = int(idx)
        # Place a short impulse
        end = min(pos + 100, n_samples)
        audio[pos:end] += np.hanning(end - pos).astype(np.float32)
        idx += beat_period
    return audio


# ---------------------------------------------------------------------------
# compute_mel_spectrogram
# ---------------------------------------------------------------------------


class TestComputeMelSpectrogram:
    def test_output_shape_frames_x_mels(self) -> None:
        waveform = _sine_wave(duration=5.0)
        mel = compute_mel_spectrogram(waveform, sr=SR, n_mels=128, hop_length=HOP)
        expected_frames = 1 + len(waveform) // HOP
        assert mel.ndim == 2
        assert mel.shape[1] == 128
        # frames dimension is approximate due to centering
        assert abs(mel.shape[0] - expected_frames) <= 2

    def test_dtype_float32(self) -> None:
        waveform = _sine_wave()
        mel = compute_mel_spectrogram(waveform)
        assert mel.dtype == np.float32

    def test_n_mels_respected(self) -> None:
        waveform = _sine_wave()
        for n_mels in (64, 128, 256):
            mel = compute_mel_spectrogram(waveform, n_mels=n_mels)
            assert mel.shape[1] == n_mels

    def test_values_are_finite(self) -> None:
        waveform = _sine_wave()
        mel = compute_mel_spectrogram(waveform)
        assert np.all(np.isfinite(mel))

    def test_silent_waveform(self) -> None:
        waveform = np.zeros(22050, dtype=np.float32)
        mel = compute_mel_spectrogram(waveform)
        assert mel.shape[1] == 128
        # Values should still be finite (very negative dB)
        assert not np.any(np.isnan(mel))


# ---------------------------------------------------------------------------
# compute_onset_features
# ---------------------------------------------------------------------------


class TestComputeOnsetFeatures:
    def test_returns_required_keys(self) -> None:
        waveform = _sine_wave()
        feats = compute_onset_features(waveform, sr=SR, hop_length=HOP)
        for key in ("onset_envelope", "onset_peak_indices", "onset_peak_times",
                    "mean_onset_strength", "std_onset_strength", "max_onset_strength"):
            assert key in feats

    def test_envelope_shape(self) -> None:
        waveform = _sine_wave(duration=5.0)
        feats = compute_onset_features(waveform, sr=SR, hop_length=HOP)
        env = feats["onset_envelope"]
        assert isinstance(env, np.ndarray)
        assert env.ndim == 1
        assert len(env) > 0

    def test_peak_times_and_indices_consistent(self) -> None:
        waveform = _sine_wave()
        feats = compute_onset_features(waveform, sr=SR, hop_length=HOP)
        assert len(feats["onset_peak_times"]) == len(feats["onset_peak_indices"])

    def test_statistics_are_scalars(self) -> None:
        waveform = _sine_wave()
        feats = compute_onset_features(waveform)
        for key in ("mean_onset_strength", "std_onset_strength", "max_onset_strength"):
            assert isinstance(feats[key], float)
            assert np.isfinite(feats[key])

    def test_max_strength_geq_mean(self) -> None:
        waveform = _click_track()
        feats = compute_onset_features(waveform)
        assert feats["max_onset_strength"] >= feats["mean_onset_strength"]


# ---------------------------------------------------------------------------
# compute_beat_features
# ---------------------------------------------------------------------------


class TestComputeBeatFeatures:
    def test_returns_required_keys(self) -> None:
        waveform = _click_track(bpm=120.0, duration=10.0)
        feats = compute_beat_features(waveform, sr=SR, hop_length=HOP)
        for key in ("bpm", "beat_timestamps", "beat_frames"):
            assert key in feats

    def test_bpm_is_scalar_float(self) -> None:
        waveform = _click_track(bpm=120.0, duration=10.0)
        feats = compute_beat_features(waveform, sr=SR, hop_length=HOP)
        assert isinstance(feats["bpm"], float)

    def test_bpm_in_reasonable_range(self) -> None:
        for target_bpm in (80.0, 120.0, 160.0):
            waveform = _click_track(bpm=target_bpm, duration=15.0)
            feats = compute_beat_features(waveform, sr=SR, hop_length=HOP)
            bpm = feats["bpm"]
            # Allow 50% relative tolerance — beat tracking on synthetic clicks
            # can return harmonics or sub-harmonics
            assert 40.0 <= bpm <= 240.0, f"BPM {bpm} out of expected range for target {target_bpm}"

    def test_beat_timestamps_is_list_of_floats(self) -> None:
        waveform = _click_track()
        feats = compute_beat_features(waveform, sr=SR)
        ts = feats["beat_timestamps"]
        assert isinstance(ts, list)
        assert all(isinstance(t, float) for t in ts)

    def test_beat_frames_is_ndarray(self) -> None:
        waveform = _click_track()
        feats = compute_beat_features(waveform, sr=SR)
        assert isinstance(feats["beat_frames"], np.ndarray)

    def test_beat_timestamps_and_frames_same_length(self) -> None:
        waveform = _click_track(duration=10.0)
        feats = compute_beat_features(waveform, sr=SR, hop_length=HOP)
        assert len(feats["beat_timestamps"]) == len(feats["beat_frames"])

    def test_beat_timestamps_monotonically_increasing(self) -> None:
        waveform = _click_track(bpm=120.0, duration=15.0)
        feats = compute_beat_features(waveform, sr=SR)
        ts = feats["beat_timestamps"]
        if len(ts) > 1:
            diffs = np.diff(ts)
            assert np.all(diffs > 0), "Beat timestamps not monotonically increasing"
