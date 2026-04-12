"""Per-segment audio feature extraction.

Slices full-video mel spectrogram and onset envelope arrays to segment time
windows and computes aggregate audio descriptors for each segment.

Aggregate descriptors computed
------------------------------
mean_rms_db          Mean mel power (dB) across frames — proxy for loudness.
mean_energy          Mean per-frame energy (converted from dB to linear power).
onset_density        Onset events per second within the segment.
beat_regularity      Std of inter-beat intervals (seconds); lower = more regular.
tempo_stability      1 / (1 + CV(IBI)) where CV = std/mean of inter-beat intervals.
spectral_centroid_mean  Mean spectral centroid (normalised mel-bin index ∈ [0,1]).
spectral_centroid_std   Frame-level spectral centroid standard deviation.
spectral_flux_mean   Mean frame-to-frame spectral flux (L2 of power differences).
spectral_flux_std    Standard deviation of spectral flux across frames.
n_beats              Number of beats in the segment.
n_mel_frames         Number of mel frames in the segment.
duration             Segment duration in seconds.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dance_dataset_builder.domain.models import Segment

# ---------------------------------------------------------------------------
# Slicing
# ---------------------------------------------------------------------------


def slice_segment_audio(
    segment: Segment,
    mel: np.ndarray,
    onset_envelope: np.ndarray,
    beat_timestamps: list[float],
    sr: int = 22050,
    hop_length: int = 512,
) -> dict[str, Any]:
    """Slice full-video audio arrays to the time window of *segment*.

    Parameters
    ----------
    segment:
        Segment whose ``time_start`` / ``time_end`` define the window.
    mel:
        Full-video mel spectrogram, shape ``[mel_frames, mel_bins]``, dB scale.
    onset_envelope:
        Full-video onset envelope, shape ``[mel_frames]``.
    beat_timestamps:
        All beat timestamps (seconds) for the video.
    sr:
        Audio sample rate in Hz (default 22050).
    hop_length:
        STFT hop length in samples (default 512).

    Returns
    -------
    dict with keys:
        - ``local_mel``:        np.ndarray ``[n_mel_frames, mel_bins]``
        - ``local_onset``:      np.ndarray ``[n_mel_frames]``
        - ``local_beat_times``: np.ndarray ``[n_segment_beats]`` (seconds, relative to segment start)
        - ``mel_start``:        int — first mel frame index (in full-video array)
        - ``mel_end``:          int — last mel frame index (exclusive)
        - ``beat_mask``:        np.ndarray bool ``[n_segment_beats]``
    """
    hop_sec = hop_length / sr
    n_mel_frames = mel.shape[0]

    mel_start = int(np.floor(segment.time_start / hop_sec))
    mel_end = int(np.ceil(segment.time_end / hop_sec))

    # Clamp to valid range
    mel_start = max(0, min(mel_start, n_mel_frames))
    mel_end = max(mel_start, min(mel_end, n_mel_frames))

    local_mel = mel[mel_start:mel_end]

    # Slice onset envelope — same grid as mel
    n_onset = len(onset_envelope)
    onset_start = min(mel_start, n_onset)
    onset_end = min(mel_end, n_onset)
    local_onset = onset_envelope[onset_start:onset_end]

    # Pad onset if shorter than mel slice (mismatch can occur at file boundary)
    if len(local_onset) < (mel_end - mel_start):
        pad = (mel_end - mel_start) - len(local_onset)
        local_onset = np.pad(local_onset, (0, pad))

    # Select beats within the segment window and make them segment-relative
    beat_arr = np.asarray(beat_timestamps, dtype=np.float64)
    beat_mask = (beat_arr >= segment.time_start) & (beat_arr < segment.time_end)
    local_beat_times = beat_arr[beat_mask] - segment.time_start

    return {
        "local_mel": local_mel,
        "local_onset": local_onset.astype(np.float32),
        "local_beat_times": local_beat_times.astype(np.float32),
        "mel_start": mel_start,
        "mel_end": mel_end,
        "beat_mask": beat_mask,
    }


# ---------------------------------------------------------------------------
# Aggregate descriptors
# ---------------------------------------------------------------------------


def _db_to_power(mel_db: np.ndarray) -> np.ndarray:
    """Convert dB-scale mel spectrogram to linear power."""
    return np.power(10.0, mel_db / 10.0).astype(np.float64)


def compute_segment_audio_features(
    segment: Segment,
    mel: np.ndarray,
    onset_envelope: np.ndarray,
    beat_timestamps: list[float],
    sr: int = 22050,
    hop_length: int = 512,
) -> dict[str, float]:
    """Compute aggregate audio descriptors for a single segment.

    Parameters
    ----------
    segment:
        Segment record with ``time_start`` / ``time_end`` set.
    mel:
        Full-video mel spectrogram, shape ``[mel_frames, mel_bins]``, dB scale.
    onset_envelope:
        Full-video onset strength envelope, shape ``[mel_frames]``.
    beat_timestamps:
        All video-level beat timestamps in seconds.
    sr:
        Audio sample rate in Hz (default 22050).
    hop_length:
        STFT hop length in samples (default 512).

    Returns
    -------
    dict[str, float]
        Mapping of feature name → scalar value.
    """
    slices = slice_segment_audio(segment, mel, onset_envelope, beat_timestamps, sr, hop_length)
    local_mel: np.ndarray = slices["local_mel"]
    local_onset: np.ndarray = slices["local_onset"]
    local_beat_times: np.ndarray = slices["local_beat_times"]

    duration = segment.time_end - segment.time_start
    n_mel_frames = local_mel.shape[0]
    n_mel_bins = local_mel.shape[1] if local_mel.ndim == 2 else 1

    features: dict[str, float] = {}

    # --- RMS / energy ---
    features["mean_rms_db"] = float(local_mel.mean()) if n_mel_frames > 0 else 0.0

    if n_mel_frames > 0:
        power = _db_to_power(local_mel)
        per_frame_energy = power.sum(axis=-1)  # sum over mel bins → [n_mel_frames]
        features["mean_energy"] = float(per_frame_energy.mean())
    else:
        features["mean_energy"] = 0.0

    # --- Onset density ---
    if duration > 0 and len(local_onset) > 0:
        # Count onset peaks via simple threshold (> mean + 0.5 * std)
        threshold = local_onset.mean() + 0.5 * local_onset.std()
        n_onsets = int(np.sum(local_onset > threshold))
        features["onset_density"] = n_onsets / duration
    else:
        features["onset_density"] = 0.0

    # --- Beat regularity and tempo stability ---
    n_beats = len(local_beat_times)
    features["n_beats"] = float(n_beats)

    if n_beats >= 2:
        ibis = np.diff(local_beat_times)  # inter-beat intervals
        ibi_mean = float(ibis.mean())
        ibi_std = float(ibis.std())
        features["beat_regularity"] = ibi_std
        cv = ibi_std / ibi_mean if ibi_mean > 0 else 0.0
        features["tempo_stability"] = 1.0 / (1.0 + cv)
    else:
        features["beat_regularity"] = 0.0
        features["tempo_stability"] = 1.0 if n_beats == 1 else 0.0

    # --- Spectral centroid (normalised mel-bin index) ---
    if n_mel_frames > 0 and n_mel_bins > 1:
        power = _db_to_power(local_mel)  # [n_mel_frames, n_mel_bins]
        bin_indices = np.arange(n_mel_bins, dtype=np.float64)
        power_sum = power.sum(axis=1, keepdims=True)
        # Avoid division by zero
        power_sum = np.where(power_sum == 0, 1.0, power_sum)
        centroid = (power * bin_indices).sum(axis=1) / power_sum[:, 0]
        norm_centroid = centroid / (n_mel_bins - 1)
        features["spectral_centroid_mean"] = float(norm_centroid.mean())
        features["spectral_centroid_std"] = float(norm_centroid.std())
    else:
        features["spectral_centroid_mean"] = 0.0
        features["spectral_centroid_std"] = 0.0

    # --- Spectral flux (L2 norm of frame-to-frame power differences) ---
    if n_mel_frames >= 2 and n_mel_bins > 0:
        power = _db_to_power(local_mel)
        diff = np.diff(power, axis=0)  # [n_mel_frames-1, n_mel_bins]
        flux = np.sqrt((diff**2).sum(axis=1))  # [n_mel_frames-1]
        features["spectral_flux_mean"] = float(flux.mean())
        features["spectral_flux_std"] = float(flux.std())
    else:
        features["spectral_flux_mean"] = 0.0
        features["spectral_flux_std"] = 0.0

    features["n_mel_frames"] = float(n_mel_frames)
    features["duration"] = duration

    return features
