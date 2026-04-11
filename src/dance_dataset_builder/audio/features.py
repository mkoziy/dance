"""Audio feature computation — mel spectrogram, beat tracking, onset features."""

from __future__ import annotations

import numpy as np
import librosa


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
