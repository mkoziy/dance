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


def _build_segment(
    *,
    grid: AlignmentGrid,
    audio_features: AudioFeatures,
    video_id: str,
    beat_start: int,
    beat_end: int,
    seg_index: int,
    bars_per_phrase: int | None = None,
) -> Segment:
    t_start = float(grid.beat_timestamps[beat_start])
    if beat_end < len(grid.beat_timestamps):
        t_end = float(grid.beat_timestamps[beat_end])
    else:
        t_end = float(audio_features.duration)

    frame_slice = frames_for_beats(grid, beat_start, beat_end)
    seg_beat_timestamps = [float(ts) for ts in grid.beat_timestamps[beat_start:beat_end]]

    return Segment(
        id=f"{video_id}_seg{seg_index:04d}",
        video_id=video_id,
        beat_start=beat_start,
        beat_end=beat_end,
        time_start=t_start,
        time_end=t_end,
        frame_start=frame_slice.start,
        frame_end=frame_slice.stop,
        bpm=audio_features.bpm,
        beat_timestamps=seg_beat_timestamps,
        bars_per_phrase=bars_per_phrase,
        mel_path="",
        pose_raw_path="",
        pose_norm_path="",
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
        segments.append(
            _build_segment(
                grid=grid,
                audio_features=audio_features,
                video_id=video_id,
                beat_start=beat_start,
                beat_end=beat_end,
                seg_index=seg_index,
            )
        )
        seg_index += 1
        beat_start += stride

    return segments


def segment_video_by_phrases(
    grid: AlignmentGrid,
    audio_features: AudioFeatures,
    video_id: str,
    stride_phrases: int,
) -> list[Segment]:
    """Slice a video into phrase-aligned Segment records."""
    n_beats = len(grid.beat_timestamps)
    if n_beats == 0:
        return []

    bars_per_phrase = max(1, audio_features.bars_per_phrase)
    segments: list[Segment] = []

    if audio_features.downbeat_timestamps:
        downbeats = np.asarray(audio_features.downbeat_timestamps, dtype=np.float64)
        bar_step = max(1, bars_per_phrase // max(1, stride_phrases))
        seg_index = 0

        for downbeat_start in range(0, len(downbeats) - bars_per_phrase, bar_step):
            t_start = float(downbeats[downbeat_start])
            t_end = float(downbeats[downbeat_start + bars_per_phrase])
            beat_start = int(np.searchsorted(grid.beat_timestamps, t_start, side="left"))
            beat_end = int(np.searchsorted(grid.beat_timestamps, t_end, side="left"))
            if beat_end <= beat_start:
                continue
            segments.append(
                _build_segment(
                    grid=grid,
                    audio_features=audio_features,
                    video_id=video_id,
                    beat_start=beat_start,
                    beat_end=beat_end,
                    seg_index=seg_index,
                    bars_per_phrase=bars_per_phrase,
                )
            )
            seg_index += 1
        return segments

    beats_per_phrase = bars_per_phrase * 4
    return [
        _build_segment(
            grid=grid,
            audio_features=audio_features,
            video_id=video_id,
            beat_start=beat_start,
            beat_end=beat_start + beats_per_phrase,
            seg_index=seg_index,
            bars_per_phrase=bars_per_phrase,
        )
        for seg_index, beat_start in enumerate(
            range(0, n_beats - beats_per_phrase + 1, max(1, beats_per_phrase // max(1, stride_phrases)))
        )
    ]
