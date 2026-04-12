"""Beat-aligned video segmentation.

Provides utilities to build a per-video AlignmentGrid and to slice the video
into overlapping or non-overlapping beat-aligned Segment records.
"""

from __future__ import annotations

import numpy as np

from dance_dataset_builder.domain.models import AudioFeatures, PoseSequence, Segment
from dance_dataset_builder.utils.alignment import (
    AlignmentGrid,
    build_alignment_grid,
    frames_for_beats,
)


def build_alignment_grid_for_video(
    audio_features: AudioFeatures,
    pose_sequence: PoseSequence,
    hop_length: int = 512,
) -> AlignmentGrid:
    """Build an AlignmentGrid for a single video.

    Parameters
    ----------
    audio_features:
        AudioFeatures from stage 02, containing beat timestamps, sample rate,
        and audio duration.
    pose_sequence:
        PoseSequence from stage 03, containing per-frame decoded timestamps.
    hop_length:
        STFT hop length in samples (default 512, matches BeatTrackingConfig).

    Returns
    -------
    AlignmentGrid
    """
    frame_timestamps = np.asarray(pose_sequence.frame_timestamps, dtype=np.float64)
    beat_timestamps = np.asarray(audio_features.beat_timestamps, dtype=np.float64)
    return build_alignment_grid(
        frame_timestamps=frame_timestamps,
        beat_timestamps=beat_timestamps,
        sr=audio_features.sample_rate,
        hop_length=hop_length,
        audio_duration=audio_features.duration,
    )


def segment_video(
    grid: AlignmentGrid,
    audio_features: AudioFeatures,
    video_id: str,
    beats_per_segment: int,
    stride: int,
) -> list[Segment]:
    """Slice a video into beat-aligned Segment records.

    Parameters
    ----------
    grid:
        AlignmentGrid for this video.
    audio_features:
        AudioFeatures providing beat timestamps, bpm, and duration.
    video_id:
        Stable video identifier used to build segment ids.
    beats_per_segment:
        Number of beats in each segment window.
    stride:
        Number of beats to advance per step.  ``stride == beats_per_segment``
        gives non-overlapping segments; ``stride < beats_per_segment`` gives
        overlapping (sliding-window) segments.

    Returns
    -------
    list[Segment] — one entry per window position, **not** quality-filtered.
        ``mel_path``, ``pose_raw_path``, and ``pose_norm_path`` are left as
        empty strings and populated later by stage 08.
    """
    n_beats = len(grid.beat_timestamps)
    segments: list[Segment] = []
    seg_index = 0

    beat_start = 0
    while beat_start + beats_per_segment <= n_beats:
        beat_end = beat_start + beats_per_segment

        t_start = float(grid.beat_timestamps[beat_start])
        # End time: next beat if within range, else end of audio
        if beat_end < n_beats:
            t_end = float(grid.beat_timestamps[beat_end])
        else:
            t_end = float(audio_features.duration)

        frame_slice = frames_for_beats(grid, beat_start, beat_end)
        frame_start = frame_slice.start
        frame_end = frame_slice.stop

        seg_beat_timestamps = [
            float(ts) for ts in grid.beat_timestamps[beat_start:beat_end]
        ]

        seg = Segment(
            id=f"{video_id}_seg{seg_index:04d}",
            video_id=video_id,
            beat_start=beat_start,
            beat_end=beat_end,
            time_start=t_start,
            time_end=t_end,
            frame_start=frame_start,
            frame_end=frame_end,
            bpm=audio_features.bpm,
            beat_timestamps=seg_beat_timestamps,
            mel_path="",
            pose_raw_path="",
            pose_norm_path="",
        )
        segments.append(seg)
        seg_index += 1
        beat_start += stride

    return segments
