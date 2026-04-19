"""Audio feature computation — mel spectrogram, beat tracking, onset features."""

from __future__ import annotations

import librosa
import numpy as np

_DOWNBEAT_FPS = 100
_PHRASE_CANDIDATES = (2, 4, 8)


def compute_mel_spectrogram(
    waveform: np.ndarray,
    sr: int = 22050,
    n_mels: int = 128,
    hop_length: int = 512,
    n_fft: int = 2048,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Compute a mel spectrogram from a mono waveform.

    Args:
        waveform: 1-D float array, shape [samples].
        sr: Sample rate in Hz.
        n_mels: Number of mel filter banks.
        hop_length: STFT hop length in samples.
        n_fft: STFT window size in samples.
        fmin: Minimum frequency for mel filter bank.
        fmax: Maximum frequency for mel filter bank (None = sr/2).

    Returns:
        2-D float32 array of shape [frames, mel_bins] in dB scale.
    """
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_mels=n_mels,
        hop_length=hop_length,
        n_fft=n_fft,
        fmin=fmin,
        fmax=fmax,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # librosa returns [mel_bins, frames]; transpose to [frames, mel_bins]
    return mel_db.T.astype(np.float32)


def compute_onset_features(
    waveform: np.ndarray,
    sr: int = 22050,
    hop_length: int = 512,
) -> dict[str, object]:
    """Compute onset-related audio features.

    Args:
        waveform: 1-D float array, shape [samples].
        sr: Sample rate in Hz.
        hop_length: Hop length in samples.

    Returns:
        Dictionary with keys:
            - ``onset_envelope``: np.ndarray, shape [frames]
            - ``onset_peak_indices``: np.ndarray of int frame indices
            - ``onset_peak_times``: np.ndarray of float seconds
            - ``mean_onset_strength``: float
            - ``std_onset_strength``: float
            - ``max_onset_strength``: float
    """
    onset_env: np.ndarray = librosa.onset.onset_strength(
        y=waveform, sr=sr, hop_length=hop_length
    )
    peak_indices: np.ndarray = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length, units="frames"
    )
    peak_times: np.ndarray = librosa.frames_to_time(
        peak_indices, sr=sr, hop_length=hop_length
    )

    return {
        "onset_envelope": onset_env.astype(np.float32),
        "onset_peak_indices": peak_indices,
        "onset_peak_times": peak_times.astype(np.float32),
        "mean_onset_strength": float(onset_env.mean()),
        "std_onset_strength": float(onset_env.std()),
        "max_onset_strength": float(onset_env.max()),
    }


def compute_beat_features(
    waveform: np.ndarray,
    sr: int = 22050,
    hop_length: int = 512,
    start_bpm: float = 120.0,
) -> dict[str, object]:
    """Estimate global tempo and beat timestamps.

    Args:
        waveform: 1-D float array, shape [samples].
        sr: Sample rate in Hz.
        hop_length: Hop length for onset envelope computation.
        start_bpm: Initial BPM guess passed to librosa.

    Returns:
        Dictionary with keys:
            - ``bpm``: float — estimated global tempo in BPM
            - ``beat_timestamps``: list[float] — beat times in seconds
            - ``beat_frames``: np.ndarray of int — beat positions in frames
    """
    tempo, beat_frames = librosa.beat.beat_track(
        y=waveform,
        sr=sr,
        hop_length=hop_length,
        start_bpm=start_bpm,
        units="frames",
    )
    beat_times: np.ndarray = librosa.frames_to_time(
        beat_frames, sr=sr, hop_length=hop_length
    )

    # librosa ≥0.10 returns tempo as a 1-element array
    bpm = float(np.atleast_1d(tempo)[0])

    return {
        "bpm": bpm,
        "beat_timestamps": beat_times.tolist(),
        "beat_frames": beat_frames,
    }


def compute_downbeat_features(
    waveform: np.ndarray,
    sr: int = 22050,
) -> dict[str, list[float]]:
    """Estimate downbeat timestamps with madmom's joint beat/downbeat tracker."""
    if waveform.size == 0:
        return {"downbeat_timestamps": []}

    try:
        from madmom.features.downbeats import (  # type: ignore[import-not-found]
            DBNDownBeatTrackingProcessor,
            RNNDownBeatProcessor,
        )

        activations = RNNDownBeatProcessor()(waveform)
        beats = DBNDownBeatTrackingProcessor(beats_per_bar=[4], fps=_DOWNBEAT_FPS)(
            activations
        )
    except Exception:
        return {"downbeat_timestamps": []}

    if beats.size == 0:
        return {"downbeat_timestamps": []}

    beat_array = np.asarray(beats, dtype=np.float32)
    downbeats = beat_array[beat_array[:, 1] == 1.0, 0]
    return {"downbeat_timestamps": downbeats.astype(np.float32).tolist()}


def detect_phrase_length(
    downbeat_timestamps: list[float],
    waveform: np.ndarray,
    sr: int = 22050,
    fallback_bars: int = 4,
) -> int:
    """Infer phrase length in bars from repeating bar-level chroma structure."""
    if waveform.size == 0 or len(downbeat_timestamps) < 3:
        return fallback_bars

    chroma = librosa.feature.chroma_stft(y=waveform, sr=sr)
    bar_vectors = _bar_chroma_vectors(chroma, downbeat_timestamps, sr, waveform.size)
    if len(bar_vectors) < 3:
        return fallback_bars

    scores: dict[int, float] = {}
    for candidate in _PHRASE_CANDIDATES:
        scores[candidate] = _autocorrelation_score(bar_vectors, candidate)

    for candidate in _PHRASE_CANDIDATES:
        if scores[candidate] >= 0.3:
            return candidate

    return fallback_bars


def _bar_chroma_vectors(
    chroma: np.ndarray,
    downbeat_timestamps: list[float],
    sr: int,
    num_samples: int,
) -> list[np.ndarray]:
    frame_count = chroma.shape[1]
    waveform_duration = num_samples / sr
    intervals = np.diff(np.asarray(downbeat_timestamps, dtype=np.float32))
    last_interval = float(np.median(intervals)) if intervals.size else 0.0
    bar_boundaries = [*downbeat_timestamps, downbeat_timestamps[-1] + last_interval]

    bar_vectors: list[np.ndarray] = []
    for start_time, end_time in zip(bar_boundaries, bar_boundaries[1:], strict=False):
        start_frame = int(
            librosa.time_to_frames(max(start_time, 0.0), sr=sr, hop_length=512)
        )
        end_frame = int(
            librosa.time_to_frames(
                min(end_time, waveform_duration),
                sr=sr,
                hop_length=512,
            )
        )
        start_frame = max(0, min(start_frame, frame_count - 1))
        end_frame = max(start_frame + 1, min(end_frame, frame_count))
        bar_vectors.append(chroma[:, start_frame:end_frame].mean(axis=1))

    return bar_vectors


def _autocorrelation_score(bar_vectors: list[np.ndarray], lag: int) -> float:
    if len(bar_vectors) <= lag:
        return 0.0

    centered = np.asarray(bar_vectors, dtype=np.float32)
    centered = centered - centered.mean(axis=0, keepdims=True)

    scores: list[float] = []
    for idx in range(len(centered) - lag):
        left = centered[idx]
        right = centered[idx + lag]
        left_norm = np.linalg.norm(left)
        right_norm = np.linalg.norm(right)
        if left_norm == 0.0 or right_norm == 0.0:
            continue
        score = float(np.dot(left, right) / (left_norm * right_norm))
        scores.append(score)

    if not scores:
        return 0.0
    return float(np.mean(scores))
