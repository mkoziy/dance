"""Stage 02 — Audio extraction.

For each accepted video from stage 01, extracts a mono WAV, computes the mel
spectrogram, beat timestamps, and onset features, then writes:
  - ``audio/{video_id}.wav``
  - ``features/audio/{video_id}.npy``  (mel spectrogram, shape [frames, mel_bins])
  - ``artifacts/02_audio_index.jsonl``
  - ``artifacts/.checkpoints/02_audio_extracted.done``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orjson
from loguru import logger

from dance_dataset_builder.audio.extractor import extract_wav, load_waveform
from dance_dataset_builder.audio.features import (
    compute_beat_features,
    compute_downbeat_features,
    detect_phrase_length,
    compute_mel_spectrogram,
    compute_onset_features,
)
from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import AudioFeatures, VideoMetadata

_CHECKPOINT_NAME = "02_audio_extracted.done"
_INDEX_NAME = "02_audio_index.jsonl"


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _index_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _INDEX_NAME


def _wav_path(output_root: Path, video_id: str) -> Path:
    return output_root / "audio" / f"{video_id}.wav"


def _mel_path(output_root: Path, video_id: str) -> Path:
    return output_root / "features" / "audio" / f"{video_id}.npy"


def process_video_audio(
    video_meta: VideoMetadata,
    config: PipelineConfig,
    output_root: Path,
) -> AudioFeatures | None:
    """Extract audio features for a single video.

    Returns an AudioFeatures instance on success, or None if extraction fails.
    """
    vid_id = video_meta.id
    wav_out = _wav_path(output_root, vid_id)
    mel_out = _mel_path(output_root, vid_id)

    # --- WAV extraction ---
    try:
        extract_wav(
            Path(video_meta.path),
            wav_out,
            sample_rate=config.audio.sample_rate,
            normalize=config.audio.normalize,
        )
    except Exception as exc:
        logger.warning("Audio extraction failed for {}: {}", vid_id, exc)
        return None

    # --- Load waveform ---
    try:
        waveform = load_waveform(wav_out, expected_sr=config.audio.sample_rate)
    except Exception as exc:
        logger.warning("Could not load waveform for {}: {}", vid_id, exc)
        return None

    sr = config.audio.sample_rate
    hop = config.beat_tracking.hop_length

    # --- Mel spectrogram ---
    mel = compute_mel_spectrogram(
        waveform,
        sr=sr,
        n_mels=config.beat_tracking.n_mel_bins,
        hop_length=hop,
    )
    mel_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_out, mel)

    # --- Beat features ---
    beat_feats = compute_beat_features(waveform, sr=sr, hop_length=hop)
    bpm: float = beat_feats["bpm"]  # type: ignore[assignment]
    beat_timestamps: list[float] = beat_feats["beat_timestamps"]  # type: ignore[assignment]
    downbeat_feats = compute_downbeat_features(waveform, sr=sr)
    downbeat_timestamps: list[float] = downbeat_feats["downbeat_timestamps"]
    bars_per_phrase = detect_phrase_length(
        downbeat_timestamps,
        waveform,
        sr=sr,
        fallback_bars=config.segmentation.phrase_detection_fallback_bars,
    )

    duration = float(len(waveform)) / sr

    return AudioFeatures(
        video_id=vid_id,
        sample_rate=sr,
        duration=duration,
        bpm=bpm,
        beat_timestamps=beat_timestamps,
        downbeat_timestamps=downbeat_timestamps,
        bars_per_phrase=bars_per_phrase,
        mel_path=str(mel_out),
    )


def run_stage_02(
    config: PipelineConfig,
    manifest: list[VideoMetadata],
    output_root: Path,
    *,
    force: bool = False,
) -> list[AudioFeatures]:
    """Run stage 02: audio extraction.

    Args:
        config: Pipeline configuration.
        manifest: Accepted VideoMetadata list from stage 01.
        output_root: Root directory for all pipeline outputs.
        force: If True, rerun even if the checkpoint sentinel exists.

    Returns:
        List of AudioFeatures objects written to the index.
    """
    sentinel = _checkpoint_path(output_root)
    index_file = _index_path(output_root)

    if sentinel.exists() and not force:
        logger.info("Stage 02 already complete (sentinel exists). Loading index.")
        return _load_index(index_file)

    logger.info("Stage 02 starting — processing {} video(s)", len(manifest))

    results: list[AudioFeatures] = []
    for video_meta in manifest:
        logger.debug("Processing audio for {}", video_meta.id)
        af = process_video_audio(video_meta, config, output_root)
        if af is not None:
            results.append(af)

    logger.info(
        "Stage 02 complete — {} / {} videos extracted successfully",
        len(results),
        len(manifest),
    )

    # Write index
    index_file.parent.mkdir(parents=True, exist_ok=True)
    with index_file.open("wb") as fh:
        for af in results:
            fh.write(af.model_dump_json_bytes())
            fh.write(b"\n")

    # Write sentinel
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    return results


def _load_index(path: Path) -> list[AudioFeatures]:
    records: list[AudioFeatures] = []
    with path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(AudioFeatures.model_validate(orjson.loads(line)))
    return records
