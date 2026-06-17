"""Stage 01 — Video ingestion.

Scans a folder of dance videos, extracts metadata via ffprobe, applies
validation rules, writes ``artifacts/01_video_manifest.jsonl``, and records
a checkpoint sentinel so subsequent runs can skip the stage.
"""

from __future__ import annotations

from pathlib import Path
import re

import orjson
from loguru import logger

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import VideoMetadata
from dance_dataset_builder.io.ffprobe import extract_video_metadata
from dance_dataset_builder.io.scanner import scan_videos

_CHECKPOINT_NAME = "01_video_manifest.done"
_MANIFEST_NAME = "01_video_manifest.jsonl"


def _channel_from_path(video_path: Path, video_root: Path) -> str | None:
    rel = video_path.relative_to(video_root)
    return rel.parts[0] if len(rel.parts) > 1 else None


def _sanitize_video_id_component(value: str) -> str:
    sanitized = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._-")
    return sanitized or "video"


def _video_id_from_path(video_path: Path, video_root: Path) -> str:
    rel = video_path.relative_to(video_root).with_suffix("")
    components = [_sanitize_video_id_component(part) for part in rel.parts]
    return "__".join(components)


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _manifest_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _MANIFEST_NAME


def validate_video(meta: VideoMetadata, config: PipelineConfig) -> list[str]:
    """Return a list of validation error strings (empty = valid)."""
    ing = config.ingestion
    errors: list[str] = []

    if ing.require_audio and not meta.has_audio:
        errors.append("no audio stream")
    if meta.duration < ing.min_duration:
        errors.append(f"duration {meta.duration:.2f}s < min {ing.min_duration}s")
    if meta.duration > ing.max_duration:
        errors.append(f"duration {meta.duration:.2f}s > max {ing.max_duration}s")
    if meta.fps < ing.min_fps:
        errors.append(f"fps {meta.fps:.2f} < min {ing.min_fps}")
    if meta.fps > ing.max_fps:
        errors.append(f"fps {meta.fps:.2f} > max {ing.max_fps}")

    return errors


def run_stage_01(
    config: PipelineConfig,
    video_root: Path,
    output_root: Path,
    *,
    force: bool = False,
) -> list[VideoMetadata]:
    """Run stage 01: video ingestion.

    Args:
        config: Pipeline configuration.
        video_root: Directory containing source video files.
        output_root: Root directory for all pipeline outputs.
        force: If True, rerun even if the checkpoint sentinel exists.

    Returns:
        List of validated VideoMetadata objects written to the manifest.
    """
    sentinel = _checkpoint_path(output_root)
    manifest = _manifest_path(output_root)

    if sentinel.exists() and not force:
        logger.info("Stage 01 already complete (sentinel exists). Loading manifest.")
        return _load_manifest(manifest)

    logger.info("Stage 01 starting — scanning {}", video_root)

    video_paths = scan_videos(video_root, config.ingestion.extensions)
    logger.info("Found {} candidate video(s)", len(video_paths))

    accepted: list[VideoMetadata] = []
    rejected: list[tuple[Path, list[str]]] = []

    for vpath in video_paths:
        try:
            meta = extract_video_metadata(vpath)
        except Exception as exc:
            logger.warning("Could not read metadata for {} — skipping: {}", vpath.name, exc)
            rejected.append((vpath, [f"metadata error: {exc}"]))
            continue

        meta = meta.model_copy(
            update={
                "id": _video_id_from_path(vpath, video_root),
                "channel": _channel_from_path(vpath, video_root),
            }
        )

        errors = validate_video(meta, config)
        if errors:
            logger.warning("Rejected {}: {}", vpath.name, "; ".join(errors))
            rejected.append((vpath, errors))
        else:
            logger.debug("Accepted {}", vpath.name)
            accepted.append(meta)

    logger.info(
        "Stage 01 complete — {} accepted, {} rejected",
        len(accepted),
        len(rejected),
    )

    # Write manifest
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("wb") as fh:
        for meta in accepted:
            fh.write(meta.model_dump_json_bytes())
            fh.write(b"\n")

    # Write sentinel
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    return accepted


def _load_manifest(path: Path) -> list[VideoMetadata]:
    """Read a previously written manifest JSONL file."""
    records: list[VideoMetadata] = []
    with path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(VideoMetadata.model_validate(orjson.loads(line)))
    return records
