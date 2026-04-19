"""Tests for audio/features.py — mel spectrogram and beat feature computation."""

from __future__ import annotations

import numpy as np
import pytest

from dance_dataset_builder.audio.features import (
    compute_beat_features,
    compute_downbeat_features,
    compute_mel_spectrogram,
    compute_onset_features,
    detect_phrase_length,
)

SR = 22050
HOP = 512
MADMOM_SR = 44100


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


def _phrase_waveform(
    phrase_bars: int,
    total_bars: int = 16,
    sr: int = SR,
    bpm: float = 120.0,
) -> tuple[np.ndarray, list[float]]:
    """Synthesize harmonic bars that repeat every *phrase_bars* bars."""
    bar_duration = 4 * 60.0 / bpm
    total_samples = int(total_bars * bar_duration * sr)
    waveform = np.zeros(total_samples, dtype=np.float32)
    downbeats = [bar_idx * bar_duration for bar_idx in range(total_bars)]

    phrase_pattern = [220.0, 277.18, 329.63, 392.0, 246.94, 293.66, 349.23, 440.0]
    for bar_idx in range(total_bars):
        freq = phrase_pattern[bar_idx % phrase_bars]
        start = int(bar_idx * bar_duration * sr)
        end = int((bar_idx + 1) * bar_duration * sr)
        t = np.linspace(0, bar_duration, end - start, endpoint=False)
        harmonic = (
            0.6 * np.sin(2 * np.pi * freq * t)
            + 0.3 * np.sin(2 * np.pi * (freq * 2) * t)
            + 0.1 * np.sin(2 * np.pi * (freq * 3) * t)
        )
        waveform[start:end] = harmonic.astype(np.float32)

    return waveform, downbeats


def _accented_four_four(
    bars: int = 4,
    sr: int = MADMOM_SR,
    bpm: float = 120.0,
) -> np.ndarray:
    """Synthesize accented 4/4 clicks for downbeat tests."""
    beat_duration = 60.0 / bpm
    total_samples = int(bars * 4 * beat_duration * sr)
    waveform = np.zeros(total_samples, dtype=np.float32)

    for beat_idx in range(bars * 4):
        start = int(beat_idx * beat_duration * sr)
        width = int(0.06 * sr)
        end = min(start + width, total_samples)
        t = np.linspace(0, (end - start) / sr, end - start, endpoint=False)
        amp = 1.0 if beat_idx % 4 == 0 else 0.35
        burst = amp * np.sin(2 * np.pi * 880.0 * t) * np.hanning(len(t))
        waveform[start:end] += burst.astype(np.float32)

    return waveform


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


class TestComputeDownbeatFeatures:
    def test_returns_downbeat_timestamps_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        waveform = _accented_four_four(bars=3)

        class FakeRNNDownBeatProcessor:
            def __call__(self, audio: np.ndarray) -> np.ndarray:
                assert audio is waveform
                return np.array(
                    [
                        [0.0, 1.0],
                        [0.2, 0.0],
                    ],
                    dtype=np.float32,
                )

        class FakeDBNDownBeatTrackingProcessor:
            def __init__(self, beats_per_bar: list[int], fps: int) -> None:
                assert beats_per_bar == [4]
                assert fps == 100

            def __call__(self, activations: np.ndarray) -> np.ndarray:
                assert activations.shape == (2, 2)
                return np.array(
                    [
                        [0.0, 1.0],
                        [0.5, 2.0],
                        [1.0, 3.0],
                        [1.5, 4.0],
                        [2.0, 1.0],
                    ],
                    dtype=np.float32,
                )

        monkeypatch.setattr(
            "madmom.features.downbeats.RNNDownBeatProcessor",
            FakeRNNDownBeatProcessor,
        )
        monkeypatch.setattr(
            "madmom.features.downbeats.DBNDownBeatTrackingProcessor",
            FakeDBNDownBeatTrackingProcessor,
        )

        feats = compute_downbeat_features(waveform, sr=MADMOM_SR)

        assert feats == {"downbeat_timestamps": [0.0, 2.0]}


class TestDetectPhraseLength:
    def test_detects_four_bar_phrase(self) -> None:
        waveform, downbeats = _phrase_waveform(phrase_bars=4, total_bars=16)

        detected = detect_phrase_length(downbeats, waveform, sr=SR, fallback_bars=8)

        assert detected == 4

    def test_detects_eight_bar_phrase(self) -> None:
        waveform, downbeats = _phrase_waveform(phrase_bars=8, total_bars=24)

        detected = detect_phrase_length(downbeats, waveform, sr=SR, fallback_bars=4)

        assert detected == 8

    def test_falls_back_when_confidence_is_low(self) -> None:
        rng = np.random.default_rng(7)
        waveform = rng.normal(0.0, 0.02, size=SR * 12).astype(np.float32)
        downbeats = [0.0, 1.5, 3.0, 4.5]

        detected = detect_phrase_length(downbeats, waveform, sr=SR, fallback_bars=4)

        assert detected == 4
