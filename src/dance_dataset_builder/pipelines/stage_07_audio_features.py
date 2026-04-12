"""Stage 07 — Per-segment audio feature aggregation.

For each segment that survived quality filtering (stage 05), this stage:

1. Groups segments by video_id.
2. Loads the full-video mel spectrogram and recomputes the onset envelope
   from the extracted WAV file.
3. Computes aggregate audio descriptors for each segment via
   ``compute_segment_audio_features``.
4. Writes a per-segment feature vector to
   ``features/segment_audio/{segment_id}.npy``.
5. Writes ``artifacts/audio_segment_features.jsonl`` and the checkpoint
   sentinel.

Outputs:
  - ``features/segment_audio/{segment_id}.npy``   flat float32 feature vector
  - ``artifacts/audio_segment_features.jsonl``    one JSON line per segment
  - ``artifacts/.checkpoints/07_audio_features.done``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orjson
from loguru import logger

from dance_dataset_builder.audio.extractor import load_waveform
from dance_dataset_builder.audio.features import compute_onset_features
from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import AudioFeatures, Segment
from dance_dataset_builder.features.audio_segment import compute_segment_audio_features

_CHECKPOINT_NAME = "07_audio_features.done"
_INDEX_NAME = "audio_segment_features.jsonl"


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _index_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _INDEX_NAME


def _feature_path(output_root: Path, segment_id: str) -> Path:
    return output_root / "features" / "segment_audio" / f"{segment_id}.npy"


def _wav_path(output_root: Path, video_id: str) -> Path:
    return output_root / "audio" / f"{video_id}.wav"


def run_stage_07(
    config: PipelineConfig,
    segments: list[Segment],
    audio_index: list[AudioFeatures],
    output_root: Path,
    *,
    force: bool = False,
) -> list[Segment]:
    """Run stage 07: per-segment audio feature aggregation.

    Parameters
    ----------
    config:
        Pipeline configuration.
    segments:
        Segment list from stage 05 (audio_features field will be populated).
    audio_index:
        AudioFeatures list from stage 02 (provides mel_path and beat_timestamps).
    output_root:
        Root directory for all pipeline outputs.
    force:
        If True, rerun even if the checkpoint sentinel exists.

    Returns
    -------
    list[Segment]
        Segments with ``audio_features`` field populated.
    """
    sentinel = _checkpoint_path(output_root)
    index_file = _index_path(output_root)

    if sentinel.exists() and not force:
        logger.info("Stage 07 already complete (sentinel exists). Loading audio features.")
        return _load_features_into_segments(segments, index_file)

    logger.info(
        "Stage 07 starting — computing audio features for {} segment(s)",
        len(segments),
    )

    # Build lookup: video_id → AudioFeatures
    audio_by_video: dict[str, AudioFeatures] = {af.video_id: af for af in audio_index}

    sr = config.audio.sample_rate
    hop = config.beat_tracking.hop_length

    feature_dir = output_root / "features" / "segment_audio"
    feature_dir.mkdir(parents=True, exist_ok=True)

    updated_segments: list[Segment] = []
    skipped = 0

    # Process segments grouped by video to amortise mel + onset loading
    video_ids_ordered: list[str] = list(dict.fromkeys(s.video_id for s in segments))

    segments_by_video: dict[str, list[Segment]] = {}
    for seg in segments:
        segments_by_video.setdefault(seg.video_id, []).append(seg)

    for video_id in video_ids_ordered:
        video_segments = segments_by_video[video_id]
        af = audio_by_video.get(video_id)
        if af is None:
            logger.warning(
                "[{}] No AudioFeatures found — skipping {} segment(s)",
                video_id,
                len(video_segments),
            )
            skipped += len(video_segments)
            updated_segments.extend(video_segments)
            continue

        # Load mel spectrogram
        mel_path = Path(af.mel_path)
        if not mel_path.exists():
            logger.warning(
                "[{}] Mel file missing ({}) — skipping {} segment(s)",
                video_id,
                mel_path,
                len(video_segments),
            )
            skipped += len(video_segments)
            updated_segments.extend(video_segments)
            continue

        try:
            mel: np.ndarray = np.load(mel_path)
        except Exception as exc:
            logger.warning("[{}] Could not load mel ({}): {}", video_id, mel_path, exc)
            skipped += len(video_segments)
            updated_segments.extend(video_segments)
            continue

        # Load waveform to compute onset envelope
        wav_path = _wav_path(output_root, video_id)
        onset_envelope: np.ndarray | None = None
        if wav_path.exists():
            try:
                waveform = load_waveform(wav_path, expected_sr=sr)
                onset_feats = compute_onset_features(waveform, sr=sr, hop_length=hop)
                onset_envelope = np.asarray(onset_feats["onset_envelope"], dtype=np.float32)
            except Exception as exc:
                logger.warning("[{}] Could not compute onset envelope: {}", video_id, exc)

        if onset_envelope is None:
            # Fall back to a zero envelope matching the mel length
            onset_envelope = np.zeros(mel.shape[0], dtype=np.float32)

        beat_timestamps = af.beat_timestamps

        for seg in video_segments:
            try:
                features = compute_segment_audio_features(
                    seg,
                    mel,
                    onset_envelope,
                    beat_timestamps,
                    sr=sr,
                    hop_length=hop,
                )
            except Exception as exc:
                logger.warning(
                    "[{}] Audio feature computation failed for segment {}: {}",
                    video_id,
                    seg.id,
                    exc,
                )
                skipped += 1
                updated_segments.append(seg)
                continue

            # Save per-segment feature vector as flat float32 array
            feat_path = _feature_path(output_root, seg.id)
            feat_arr = np.array(list(features.values()), dtype=np.float32)
            np.save(feat_path, feat_arr)

            updated_seg = seg.model_copy(update={"audio_features": features})
            updated_segments.append(updated_seg)

    n_with_features = sum(1 for s in updated_segments if s.audio_features is not None)
    logger.info(
        "Stage 07 complete — {} segment(s) with audio features, {} skipped",
        n_with_features,
        skipped,
    )

    # Write artifacts/audio_segment_features.jsonl
    index_file.parent.mkdir(parents=True, exist_ok=True)
    with index_file.open("wb") as fh:
        for seg in updated_segments:
            if seg.audio_features is not None:
                record = {
                    "segment_id": seg.id,
                    "video_id": seg.video_id,
                    "audio_features": seg.audio_features,
                }
                fh.write(orjson.dumps(record))
                fh.write(b"\n")

    # Write checkpoint sentinel
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    return updated_segments


def _load_features_into_segments(
    segments: list[Segment],
    index_file: Path,
) -> list[Segment]:
    """Reload audio_features from the artifact index into segments."""
    if not index_file.exists():
        return segments

    features_by_id: dict[str, dict[str, float]] = {}
    with index_file.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                record = orjson.loads(line)
                features_by_id[record["segment_id"]] = record["audio_features"]

    updated: list[Segment] = []
    for seg in segments:
        if seg.id in features_by_id:
            updated.append(seg.model_copy(update={"audio_features": features_by_id[seg.id]}))
        else:
            updated.append(seg)
    return updated
