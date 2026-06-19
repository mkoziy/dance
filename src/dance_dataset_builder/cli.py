"""Command-line entrypoints for the dance dataset builder pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

import orjson
from loguru import logger
from pydantic import BaseModel

from dance_dataset_builder.config.loader import load_config
from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.dataset.splitter import assign_splits, write_split_assignments
from dance_dataset_builder.dataset.text_labels import apply_text_labels, write_text_labels
from dance_dataset_builder.dataset.training import build_training_samples
from dance_dataset_builder.domain.models import (
    AudioFeatures,
    DatasetRecord,
    PoseSequence,
    Segment,
    TrainingSampleSpec,
    VideoMetadata,
)
from dance_dataset_builder.pipelines.stage_01_ingest import run_stage_01
from dance_dataset_builder.pipelines.stage_02_audio import run_stage_02
from dance_dataset_builder.pipelines.stage_03_pose import run_stage_03
from dance_dataset_builder.pipelines.stage_05_segment import run_stage_05
from dance_dataset_builder.pipelines.stage_06_motion_features import run_stage_06
from dance_dataset_builder.pipelines.stage_07_audio_features import run_stage_07
from dance_dataset_builder.pipelines.stage_08_assemble import run_stage_08
from dance_dataset_builder.pipelines.stage_09_cluster import run_stage_09
from dance_dataset_builder.pipelines.stage_10_qa import run_stage_10
from dance_dataset_builder.review.server import serve_review_app
from dance_dataset_builder.segmentation.segmenter import build_alignment_grid_for_video
from dance_dataset_builder.training.eval import evaluate_mobile_baseline
from dance_dataset_builder.training.trainer import train_mobile_baseline
from dance_dataset_builder.utils.alignment import check_alignment

T = TypeVar("T", bound=BaseModel)

_PIPELINE_ORDER = ("01", "02", "03", "05", "08", "06", "07", "09", "10")


def _load_jsonl(path: Path, model_type: type[T]) -> list[T]:
    if not path.exists():
        return []

    records: list[T] = []
    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                records.append(model_type.model_validate(orjson.loads(line)))
    return records


def _load_feature_index(path: Path, field_name: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}

    features_by_id: dict[str, dict[str, Any]] = {}
    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            record = orjson.loads(line)
            features_by_id[record["segment_id"]] = record[field_name]
    return features_by_id


def _load_manifest(output_root: Path) -> list[VideoMetadata]:
    return _load_jsonl(output_root / "artifacts" / "01_video_manifest.jsonl", VideoMetadata)


def _load_audio_index(output_root: Path) -> list[AudioFeatures]:
    return _load_jsonl(output_root / "artifacts" / "02_audio_index.jsonl", AudioFeatures)


def _load_pose_index(output_root: Path) -> list[PoseSequence]:
    return _load_jsonl(output_root / "artifacts" / "03_pose_index.jsonl", PoseSequence)


def _load_segment_index(output_root: Path) -> list[Segment]:
    return _load_jsonl(output_root / "artifacts" / "05_segment_index.jsonl", Segment)


def _load_dataset_records(output_root: Path) -> list[DatasetRecord]:
    return _load_jsonl(output_root / "dataset" / "metadata.jsonl", DatasetRecord)


def _load_cluster_report(output_root: Path) -> dict[str, Any] | None:
    path = output_root / "artifacts" / "09_cluster_report.json"
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _segments_with_array_paths(
    segments: list[Segment], records: list[DatasetRecord]
) -> list[Segment]:
    records_by_id = {record.segment_id: record for record in records}
    return [
        segment.model_copy(
            update={
                "mel_path": records_by_id[segment.id].mel_path,
                "pose_raw_path": records_by_id[segment.id].pose_raw_path,
                "pose_norm_path": records_by_id[segment.id].pose_norm_path,
            }
        )
        if segment.id in records_by_id
        else segment
        for segment in segments
    ]


def _merge_segment_features_into_records(
    records: list[DatasetRecord], segments: list[Segment]
) -> list[DatasetRecord]:
    segments_by_id = {segment.id: segment for segment in segments}
    merged: list[DatasetRecord] = []
    for record in records:
        segment = segments_by_id.get(record.segment_id)
        if segment is None:
            merged.append(record)
            continue
        merged.append(
            record.model_copy(
                update={
                    "motion_features": segment.motion_features,
                    "audio_features": segment.audio_features,
                }
            )
        )
    return merged


def _hydrate_records_with_feature_artifacts(output_root: Path) -> list[DatasetRecord]:
    records = _load_dataset_records(output_root)
    motion_by_id = _load_feature_index(
        output_root / "artifacts" / "motion_features.jsonl", "motion_features"
    )
    audio_by_id = _load_feature_index(
        output_root / "artifacts" / "audio_segment_features.jsonl", "audio_features"
    )

    hydrated: list[DatasetRecord] = []
    for record in records:
        hydrated.append(
            record.model_copy(
                update={
                    "motion_features": motion_by_id.get(record.segment_id),
                    "audio_features": audio_by_id.get(record.segment_id),
                }
            )
        )
    return hydrated


def _log_stage(stage: str, status: str, start_time: float, **extra: Any) -> None:
    runtime = time.perf_counter() - start_time
    payload = {"stage": stage, "runtime_s": round(runtime, 3), "status": status, **extra}
    logger.bind(**payload).info("stage={stage} status={status} runtime={runtime_s}s", **payload)


def _run_alignment_checks(config: PipelineConfig, output_root: Path) -> dict[str, list[str]]:
    audio_by_id = {item.video_id: item for item in _load_audio_index(output_root)}
    pose_by_id = {item.video_id: item for item in _load_pose_index(output_root)}

    issues: dict[str, list[str]] = {}
    for video_id in sorted(set(audio_by_id) & set(pose_by_id)):
        audio_features = audio_by_id[video_id]
        pose_sequence = pose_by_id[video_id]
        grid = build_alignment_grid_for_video(
            audio_features, pose_sequence, hop_length=config.beat_tracking.hop_length
        )
        pose_duration = (
            pose_sequence.frame_timestamps[-1] if pose_sequence.frame_timestamps else 0.0
        )
        errors = check_alignment(grid, audio_features.duration, pose_duration)
        if errors:
            issues[video_id] = errors
            for error in errors:
                logger.bind(stage="04", video_id=video_id, warning=error).warning(error)
    return issues


def _run_full_pipeline(
    config: PipelineConfig, video_root: Path, output_root: Path, force: bool
) -> dict[str, Any]:
    manifest = run_stage_01(config, video_root, output_root, force=force)
    audio_index = run_stage_02(config, manifest, output_root, force=force)
    pose_index = run_stage_03(config, manifest, output_root, force=force)
    segments = run_stage_05(config, audio_index, pose_index, output_root, force=force)

    records = run_stage_08(config, segments, audio_index, pose_index, output_root, force=force)
    path_enriched_segments = _segments_with_array_paths(segments, records)
    motion_segments = run_stage_06(config, path_enriched_segments, output_root, force=force)
    feature_segments = run_stage_07(config, motion_segments, audio_index, output_root, force=force)
    records_with_features = _merge_segment_features_into_records(records, feature_segments)
    clustered_records = run_stage_09(config, records_with_features, output_root, force=force)
    split_records = assign_splits(clustered_records, config)
    write_split_assignments(split_records, output_root)
    labeled_records = apply_text_labels(split_records, _load_cluster_report(output_root))
    write_text_labels(labeled_records, output_root)
    qa_result = run_stage_10(config, labeled_records, output_root, force=force)

    return {
        "manifest": manifest,
        "audio_index": audio_index,
        "pose_index": pose_index,
        "segments": feature_segments,
        "records": labeled_records,
        "qa": qa_result,
    }


def _run_requested_stage(
    stage: str, config: PipelineConfig, video_root: Path, output_root: Path, force: bool
) -> Any:
    if stage == "01":
        return run_stage_01(config, video_root, output_root, force=force)
    if stage == "02":
        return run_stage_02(config, _load_manifest(output_root), output_root, force=force)
    if stage == "03":
        return run_stage_03(config, _load_manifest(output_root), output_root, force=force)
    if stage == "05":
        return run_stage_05(
            config,
            _load_audio_index(output_root),
            _load_pose_index(output_root),
            output_root,
            force=force,
        )
    if stage == "08":
        return run_stage_08(
            config,
            _load_segment_index(output_root),
            _load_audio_index(output_root),
            _load_pose_index(output_root),
            output_root,
            force=force,
        )
    if stage == "06":
        records = _load_dataset_records(output_root)
        segments = _segments_with_array_paths(_load_segment_index(output_root), records)
        return run_stage_06(config, segments, output_root, force=force)
    if stage == "07":
        records = _load_dataset_records(output_root)
        segments = _segments_with_array_paths(_load_segment_index(output_root), records)
        return run_stage_07(
            config, segments, _load_audio_index(output_root), output_root, force=force
        )
    if stage == "09":
        return run_stage_09(
            config, _hydrate_records_with_feature_artifacts(output_root), output_root, force=force
        )
    if stage == "10":
        return run_stage_10(
            config, _hydrate_records_with_feature_artifacts(output_root), output_root, force=force
        )
    raise ValueError(f"Unsupported stage: {stage}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dance-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser, *, include_video_root: bool = False) -> None:
        subparser.add_argument("--config", type=Path, required=True)
        subparser.add_argument("--force", action="store_true")
        if include_video_root:
            subparser.add_argument("--video-root", type=Path, default=Path("."))

    add_common(subparsers.add_parser("scan-videos"), include_video_root=True)
    add_common(subparsers.add_parser("extract-audio"))
    add_common(subparsers.add_parser("extract-pose"))
    add_common(subparsers.add_parser("align"))
    add_common(subparsers.add_parser("segment"))
    add_common(subparsers.add_parser("compute-features"))
    add_common(subparsers.add_parser("cluster"))
    add_common(subparsers.add_parser("build-dataset"))
    training = subparsers.add_parser("build-training-dataset")
    add_common(training)
    training.add_argument("--audio-context-seconds", type=float, default=2.0)
    training.add_argument("--audio-frame-count", type=int, default=86)
    training.add_argument("--pose-history-seconds", type=float, default=1.0)
    training.add_argument("--pose-history-frame-count", type=int, default=20)
    training.add_argument("--pose-target-seconds", type=float, default=1.0)
    training.add_argument("--pose-target-frame-count", type=int, default=20)
    training.add_argument("--sample-stride-seconds", type=float, default=0.5)
    add_common(subparsers.add_parser("train-baseline"))
    eval_baseline = subparsers.add_parser("eval-baseline")
    add_common(eval_baseline)
    eval_baseline.add_argument("--split", choices=["train", "val", "test"], default="val")
    eval_baseline.add_argument("--max-samples", type=int, default=16)
    eval_baseline.add_argument("--checkpoint", type=Path)
    add_common(subparsers.add_parser("qa"))
    review = subparsers.add_parser("review")
    add_common(review)
    review.add_argument("--host", default="127.0.0.1")
    review.add_argument("--port", type=int, default=8000)

    run_all = subparsers.add_parser("run-all")
    add_common(run_all, include_video_root=True)
    run_all.add_argument("--stage", choices=_PIPELINE_ORDER)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    output_root = config.output_root
    video_root = getattr(args, "video_root", Path("."))
    force = bool(args.force)

    start_time = time.perf_counter()

    try:
        if args.command == "scan-videos":
            run_stage_01(config, video_root, output_root, force=force)
            return 0
        if args.command == "extract-audio":
            run_stage_02(config, _load_manifest(output_root), output_root, force=force)
            return 0
        if args.command == "extract-pose":
            run_stage_03(config, _load_manifest(output_root), output_root, force=force)
            return 0
        if args.command == "align":
            _run_alignment_checks(config, output_root)
            return 0
        if args.command == "segment":
            run_stage_05(
                config,
                _load_audio_index(output_root),
                _load_pose_index(output_root),
                output_root,
                force=force,
            )
            return 0
        if args.command == "build-dataset":
            run_stage_08(
                config,
                _load_segment_index(output_root),
                _load_audio_index(output_root),
                _load_pose_index(output_root),
                output_root,
                force=force,
            )
            return 0
        if args.command == "compute-features":
            records = _load_dataset_records(output_root)
            segments = _segments_with_array_paths(_load_segment_index(output_root), records)
            motion_segments = run_stage_06(config, segments, output_root, force=force)
            run_stage_07(
                config, motion_segments, _load_audio_index(output_root), output_root, force=force
            )
            return 0
        if args.command == "cluster":
            run_stage_09(
                config,
                _hydrate_records_with_feature_artifacts(output_root),
                output_root,
                force=force,
            )
            return 0
        if args.command == "build-training-dataset":
            spec = TrainingSampleSpec(
                audio_context_seconds=args.audio_context_seconds,
                audio_frame_count=args.audio_frame_count,
                pose_history_seconds=args.pose_history_seconds,
                pose_history_frame_count=args.pose_history_frame_count,
                pose_target_seconds=args.pose_target_seconds,
                pose_target_frame_count=args.pose_target_frame_count,
                sample_stride_seconds=args.sample_stride_seconds,
            )
            build_training_samples(_load_dataset_records(output_root), spec, output_root)
            return 0
        if args.command == "train-baseline":
            train_mobile_baseline(output_root, config)
            return 0
        if args.command == "eval-baseline":
            evaluate_mobile_baseline(
                output_root,
                config,
                split=args.split,
                max_samples=args.max_samples,
                checkpoint_path=args.checkpoint,
            )
            return 0
        if args.command == "qa":
            run_stage_10(
                config,
                _hydrate_records_with_feature_artifacts(output_root),
                output_root,
                force=force,
            )
            return 0
        if args.command == "review":
            serve_review_app(output_root, host=args.host, port=args.port)
            return 0
        if args.command == "run-all":
            if args.stage:
                _run_requested_stage(args.stage, config, video_root, output_root, force)
            else:
                _run_full_pipeline(config, video_root, output_root, force)
            return 0
    except Exception as exc:
        logger.bind(stage=args.command, failure=str(exc)).exception("command failed")
        return 1
    finally:
        _log_stage(args.command, "finished", start_time, force=force)

    return 1


def _script_main(command: str) -> int:
    return main([command, *sys.argv[1:]])


def scan_videos_cmd() -> int:
    return _script_main("scan-videos")


def extract_audio_cmd() -> int:
    return _script_main("extract-audio")


def extract_pose_cmd() -> int:
    return _script_main("extract-pose")


def align_cmd() -> int:
    return _script_main("align")


def segment_cmd() -> int:
    return _script_main("segment")


def compute_features_cmd() -> int:
    return _script_main("compute-features")


def cluster_cmd() -> int:
    return _script_main("cluster")


def build_dataset_cmd() -> int:
    return _script_main("build-dataset")


def build_training_dataset_cmd() -> int:
    return _script_main("build-training-dataset")


def train_baseline_cmd() -> int:
    return _script_main("train-baseline")


def eval_baseline_cmd() -> int:
    return _script_main("eval-baseline")


def qa_cmd() -> int:
    return _script_main("qa")


def review_cmd() -> int:
    return _script_main("review")
