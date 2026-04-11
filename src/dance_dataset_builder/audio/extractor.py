"""Audio extraction utilities — pull mono WAV from video files."""

from __future__ import annotations

from pathlib import Path

import ffmpeg
import numpy as np
from loguru import logger


def extract_wav(
    video_path: Path,
    output_path: Path,
    sample_rate: int = 22050,
    *,
    normalize: bool = True,
) -> None:
    """Extract a mono WAV from *video_path* and write it to *output_path*.

    Args:
        video_path: Source video file.
        output_path: Destination .wav path (parent directory must exist or will
            be created).
        sample_rate: Target sample rate in Hz.
        normalize: Apply ffmpeg loudnorm filter to normalise loudness.

    Raises:
        RuntimeError: If ffmpeg exits with a non-zero return code.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stream = ffmpeg.input(str(video_path))
    audio = stream.audio

    filters: list[str] = ["aformat=channel_layouts=mono"]
    if normalize:
        filters.append("loudnorm")

    audio = audio.filter_multi_output("aformat", channel_layouts="mono")  # type: ignore[assignment]
    # Rebuild cleanly using ffmpeg-python's filter chain
    audio = ffmpeg.input(str(video_path)).audio
    for f in filters:
        parts = f.split("=", 1)
        fname = parts[0]
        fargs = parts[1] if len(parts) > 1 else ""
        kwargs: dict[str, str] = {}
        if fargs:
            for kv in fargs.split(":"):
                k, _, v = kv.partition("=")
                kwargs[k] = v
        audio = audio.filter(fname, **kwargs) if kwargs else audio.filter(fname)

    try:
        (
            audio.output(
                str(output_path),
                ar=sample_rate,
                ac=1,
                acodec="pcm_s16le",
            )
            .overwrite_output()
            .run(quiet=True)
        )
    except ffmpeg.Error as exc:
        raise RuntimeError(
            f"ffmpeg failed extracting audio from {video_path.name}: {exc.stderr.decode(errors='replace') if exc.stderr else exc}"
        ) from exc

    logger.debug("Extracted WAV: {} -> {}", video_path.name, output_path)


def load_waveform(path: Path, expected_sr: int = 22050) -> np.ndarray:
    """Load a mono WAV file and return the waveform as a float32 array.

    Args:
        path: Path to the .wav file.
        expected_sr: Expected sample rate. A warning is logged if it differs.

    Returns:
        1-D float32 numpy array of shape [samples].

    Raises:
        FileNotFoundError: If *path* does not exist.
        RuntimeError: If the file cannot be decoded.
    """
    import soundfile as sf

    if not path.exists():
        raise FileNotFoundError(f"Waveform file not found: {path}")

    waveform, sr = sf.read(str(path), dtype="float32", always_2d=False)

    if sr != expected_sr:
        logger.warning(
            "Loaded waveform has sr={} but expected {}. Path: {}",
            sr,
            expected_sr,
            path,
        )

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if len(waveform) == 0:
        raise RuntimeError(f"Waveform at {path} is empty (0 samples).")

    return waveform
