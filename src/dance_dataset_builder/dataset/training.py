"""Build fixed-window training samples from assembled dataset records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger
from tqdm import tqdm

from dance_dataset_builder.dataset.writer import write_jsonl
from dance_dataset_builder.domain.models import DatasetRecord, TrainingSample, TrainingSampleSpec

_EPSILON = 1e-9


def _sample_times(start_time: float, end_time: float, frame_count: int) -> np.ndarray:
    step = (end_time - start_time) / frame_count
    return start_time + step * (np.arange(frame_count, dtype=np.float64) + 0.5)


def _resample_window(
    array: np.ndarray,
    *,
    segment_duration: float,
    start_time: float,
    end_time: float,
    output_length: int,
) -> np.ndarray:
    if array.ndim < 1:
        raise ValueError("Expected array with at least one dimension")
    if output_length <= 0:
        raise ValueError(f"output_length must be positive, got {output_length}")
    if segment_duration <= 0:
        raise ValueError(f"segment_duration must be positive, got {segment_duration}")
    if end_time <= start_time:
        raise ValueError(
            f"Window end must be greater than start, got start={start_time}, end={end_time}"
        )

    source_length = array.shape[0]
    if source_length == 0:
        raise ValueError("Cannot resample an empty array")
    if source_length == 1:
        return np.repeat(array, output_length, axis=0)

    times = _sample_times(start_time, end_time, output_length)
    positions = np.clip((times / segment_duration) * (source_length - 1), 0.0, source_length - 1)
    left_idx = np.floor(positions).astype(np.int64)
    right_idx = np.clip(left_idx + 1, 0, source_length - 1)
    alpha = (positions - left_idx).reshape((-1,) + (1,) * (array.ndim - 1))

    sampled = array[left_idx] * (1.0 - alpha) + array[right_idx] * alpha
    return sampled.astype(array.dtype, copy=False)


def _window_start_times(record_duration: float, spec: TrainingSampleSpec) -> list[float]:
    earliest_target_start = max(spec.audio_context_seconds, spec.pose_history_seconds)
    latest_target_start = record_duration - spec.pose_target_seconds
    if latest_target_start + _EPSILON < earliest_target_start:
        return []

    times: list[float] = []
    target_start = earliest_target_start
    while target_start <= latest_target_start + _EPSILON:
        times.append(round(target_start, 6))
        target_start += spec.sample_stride_seconds
    return times


def build_training_samples(
    records: list[DatasetRecord],
    spec: TrainingSampleSpec,
    output_root: Path,
) -> list[TrainingSample]:
    """Materialize fixed-window samples and return their metadata records."""
    training_root = output_root / "training"
    audio_root = training_root / "audio_context"
    history_root = training_root / "pose_history"
    target_root = training_root / "pose_target"
    audio_root.mkdir(parents=True, exist_ok=True)
    history_root.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(parents=True, exist_ok=True)
    (training_root / "spec.json").write_bytes(spec.model_dump_json_bytes())

    samples: list[TrainingSample] = []
    sample_count = 0

    for record in tqdm(records, desc="Building training samples", unit="segment"):
        duration = record.time_end - record.time_start
        if duration <= 0:
            continue

        mel = np.load(record.mel_path)
        pose_norm = np.load(record.pose_norm_path)

        for window_idx, target_start in enumerate(_window_start_times(duration, spec)):
            audio_start = target_start - spec.audio_context_seconds
            target_end = target_start + spec.pose_target_seconds
            sample_id = f"{record.segment_id}_sample{window_idx:04d}"

            audio_context = _resample_window(
                mel,
                segment_duration=duration,
                start_time=audio_start,
                end_time=target_start,
                output_length=spec.audio_frame_count,
            )
            pose_target = _resample_window(
                pose_norm,
                segment_duration=duration,
                start_time=target_start,
                end_time=target_end,
                output_length=spec.pose_target_frame_count,
            )

            audio_path = audio_root / f"{sample_id}.npy"
            target_path = target_root / f"{sample_id}.npy"
            np.save(audio_path, audio_context)
            np.save(target_path, pose_target)

            pose_history_path: Path | None = None
            if spec.pose_history_frame_count > 0 and spec.pose_history_seconds > 0:
                pose_history = _resample_window(
                    pose_norm,
                    segment_duration=duration,
                    start_time=target_start - spec.pose_history_seconds,
                    end_time=target_start,
                    output_length=spec.pose_history_frame_count,
                )
                pose_history_path = history_root / f"{sample_id}.npy"
                np.save(pose_history_path, pose_history)

            local_beats = [
                beat_time - audio_start
                for beat_time in record.beat_timestamps
                if audio_start <= beat_time <= target_end
            ]
            samples.append(
                TrainingSample(
                    sample_id=sample_id,
                    segment_id=record.segment_id,
                    video_id=record.video_id,
                    split=record.split,
                    audio_start_time=audio_start,
                    audio_end_time=target_start,
                    target_start_time=target_start,
                    target_end_time=target_end,
                    bpm=record.bpm,
                    beat_timestamps=local_beats,
                    audio_context_path=str(audio_path),
                    pose_history_path=str(pose_history_path) if pose_history_path else None,
                    pose_target_path=str(target_path),
                )
            )
            sample_count += 1

    write_jsonl(samples, training_root / "metadata.jsonl")
    logger.info(
        "built training dataset: {} segments -> {} samples",
        len(records),
        sample_count,
    )
    return samples
