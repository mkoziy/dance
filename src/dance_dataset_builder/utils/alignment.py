"""Audio–video alignment utilities.

Provides AlignmentGrid, which maps between three time-indexed streams:
  - video frames (decoded PTS timestamps)
  - mel spectrogram frames (hop_length-based grid)
  - beat timestamps (from librosa beat tracker)

All index lookups use searchsorted for O(log n) performance and are
robust to floating-point rounding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AlignmentGrid:
    """Alignment grid tying together video frames, mel frames, and beats.

    Attributes
    ----------
    fps:
        Video frame rate in frames per second.
    sample_rate:
        Audio sample rate in Hz (typically 22050).
    hop_length:
        STFT hop length in audio samples (typically 512).
    frame_timestamps:
        1-D array of shape [n_frames] — decoded PTS in seconds for each
        video frame, in ascending order.
    mel_timestamps:
        1-D array of shape [n_mel_frames] — centre time in seconds for
        each mel spectrogram column, computed as ``hop_length / sample_rate``.
    beat_timestamps:
        1-D array of shape [n_beats] — time in seconds for each beat
        detected by librosa, in ascending order.
    """

    fps: float
    sample_rate: int
    hop_length: int
    frame_timestamps: np.ndarray  # [n_frames]
    mel_timestamps: np.ndarray    # [n_mel_frames]
    beat_timestamps: np.ndarray   # [n_beats]


def build_alignment_grid(
    frame_timestamps: np.ndarray,
    beat_timestamps: np.ndarray,
    sr: int,
    hop_length: int,
    audio_duration: float | None = None,
) -> AlignmentGrid:
    """Construct an AlignmentGrid from decoded frame timestamps and beats.

    Parameters
    ----------
    frame_timestamps:
        Monotonically increasing 1-D array of PTS times (seconds) for
        each decoded video frame.
    beat_timestamps:
        1-D array of beat times in seconds from librosa.
    sr:
        Audio sample rate (Hz).
    hop_length:
        STFT hop length in samples.
    audio_duration:
        Total audio duration in seconds.  When provided, the mel timestamp
        grid extends to cover the full audio file.  When None, the grid
        ends at the last frame timestamp.

    Returns
    -------
    AlignmentGrid
    """
    frame_timestamps = np.asarray(frame_timestamps, dtype=np.float64)
    beat_timestamps = np.asarray(beat_timestamps, dtype=np.float64)

    # Derive FPS from frame timestamps when there are at least 2 frames.
    if len(frame_timestamps) >= 2:
        fps = float(1.0 / np.median(np.diff(frame_timestamps)))
    elif len(frame_timestamps) == 1:
        fps = 0.0
    else:
        fps = 0.0

    # Mel timestamp grid: centre of each hop window.
    duration = audio_duration if audio_duration is not None else float(frame_timestamps[-1]) if len(frame_timestamps) > 0 else 0.0
    hop_duration = hop_length / sr
    n_mel = int(np.ceil(duration / hop_duration)) + 1
    mel_timestamps = np.arange(n_mel, dtype=np.float64) * hop_duration

    return AlignmentGrid(
        fps=fps,
        sample_rate=sr,
        hop_length=hop_length,
        frame_timestamps=frame_timestamps,
        mel_timestamps=mel_timestamps,
        beat_timestamps=beat_timestamps,
    )


def seconds_to_frame(grid: AlignmentGrid, t: float) -> int:
    """Return the index of the video frame closest to time *t* (seconds).

    Uses binary search on ``grid.frame_timestamps``.  Clamps to valid
    index range ``[0, n_frames - 1]``.
    """
    idx = int(np.searchsorted(grid.frame_timestamps, t, side="left"))
    n = len(grid.frame_timestamps)
    if n == 0:
        return 0
    if idx >= n:
        return n - 1
    if idx == 0:
        return 0
    # Pick the nearer of idx-1 and idx.
    if abs(grid.frame_timestamps[idx - 1] - t) <= abs(grid.frame_timestamps[idx] - t):
        return idx - 1
    return idx


def seconds_to_mel_frame(grid: AlignmentGrid, t: float) -> int:
    """Return the mel spectrogram column index closest to time *t*.

    Clamps to ``[0, n_mel_frames - 1]``.
    """
    idx = int(np.searchsorted(grid.mel_timestamps, t, side="left"))
    n = len(grid.mel_timestamps)
    if n == 0:
        return 0
    if idx >= n:
        return n - 1
    if idx == 0:
        return 0
    if abs(grid.mel_timestamps[idx - 1] - t) <= abs(grid.mel_timestamps[idx] - t):
        return idx - 1
    return idx


def frames_for_beats(grid: AlignmentGrid, beat_start: int, beat_end: int) -> slice:
    """Return a slice of video frame indices covering beats [beat_start, beat_end).

    Parameters
    ----------
    beat_start:
        Index into ``grid.beat_timestamps`` for the first beat (inclusive).
    beat_end:
        Index into ``grid.beat_timestamps`` for the last beat (exclusive).
        Pass ``len(grid.beat_timestamps)`` to extend to the end of the video.

    Returns
    -------
    slice
        ``slice(start_frame, end_frame)`` where end_frame is exclusive.
    """
    n_beats = len(grid.beat_timestamps)
    n_frames = len(grid.frame_timestamps)

    t_start = grid.beat_timestamps[beat_start]
    # If beat_end is past the last beat, use the end of the video.
    if beat_end >= n_beats:
        t_end = float(grid.frame_timestamps[-1]) if n_frames > 0 else t_start
        end_frame = n_frames
    else:
        t_end = grid.beat_timestamps[beat_end]
        end_frame = seconds_to_frame(grid, t_end)

    start_frame = seconds_to_frame(grid, t_start)
    return slice(start_frame, end_frame)


def mel_frames_for_beats(grid: AlignmentGrid, beat_start: int, beat_end: int) -> slice:
    """Return a slice of mel spectrogram columns covering beats [beat_start, beat_end).

    Parameters
    ----------
    beat_start:
        Index into ``grid.beat_timestamps`` for the first beat (inclusive).
    beat_end:
        Index into ``grid.beat_timestamps`` for the last beat (exclusive).
        Pass ``len(grid.beat_timestamps)`` to extend to the end of audio.

    Returns
    -------
    slice
        ``slice(start_mel, end_mel)`` where end_mel is exclusive.
    """
    n_beats = len(grid.beat_timestamps)
    n_mel = len(grid.mel_timestamps)

    t_start = grid.beat_timestamps[beat_start]
    if beat_end >= n_beats:
        t_end = float(grid.mel_timestamps[-1]) if n_mel > 0 else t_start
        end_mel = n_mel
    else:
        t_end = grid.beat_timestamps[beat_end]
        end_mel = seconds_to_mel_frame(grid, t_end)

    start_mel = seconds_to_mel_frame(grid, t_start)
    return slice(start_mel, end_mel)


def check_alignment(
    grid: AlignmentGrid,
    audio_duration: float,
    pose_duration: float,
    tolerance: float = 0.1,
) -> list[str]:
    """Validate that pose and audio durations are mutually consistent.

    Parameters
    ----------
    grid:
        The alignment grid for this video.
    audio_duration:
        Total audio duration in seconds (from WAV file or ffprobe).
    pose_duration:
        Duration covered by the pose sequence, i.e. the timestamp of the
        last decoded frame.
    tolerance:
        Maximum allowed absolute difference in seconds (default 100 ms).

    Returns
    -------
    list[str]
        Empty list if everything is consistent; otherwise one or more
        human-readable error strings describing the problems found.
    """
    errors: list[str] = []

    diff = abs(audio_duration - pose_duration)
    if diff > tolerance:
        errors.append(
            f"pose duration ({pose_duration:.3f}s) and audio duration "
            f"({audio_duration:.3f}s) differ by {diff:.3f}s "
            f"(tolerance={tolerance:.3f}s)"
        )

    if len(grid.frame_timestamps) == 0:
        errors.append("alignment grid has no video frame timestamps")

    if len(grid.beat_timestamps) == 0:
        errors.append("alignment grid has no beat timestamps")

    if len(grid.mel_timestamps) == 0:
        errors.append("alignment grid has no mel frame timestamps")

    return errors
