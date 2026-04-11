"""ffprobe-based video metadata extraction."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from dance_dataset_builder.domain.models import VideoMetadata


def _parse_fps(fps_str: str) -> float:
    """Parse a fractional FPS string such as '30000/1001' or '30'."""
    if "/" in fps_str:
        parts = fps_str.split("/")
        num, den = float(parts[0]), float(parts[1])
        if den == 0.0:
            return 0.0
        return num / den
    return float(fps_str)


def _parse_ffprobe_output(path: Path, data: dict) -> VideoMetadata:  # type: ignore[type-arg]
    """Build a VideoMetadata from raw ffprobe JSON."""
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if video_stream is None:
        raise ValueError(f"No video stream found in {path}")

    fmt = data.get("format", {})
    duration_str = fmt.get("duration") or video_stream.get("duration")
    if duration_str is None:
        raise ValueError(f"Cannot determine duration for {path}")
    duration = float(duration_str)

    try:
        width = int(video_stream["width"])
        height = int(video_stream["height"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Cannot determine frame dimensions for {path}") from exc

    codec = video_stream.get("codec_name", "unknown")

    fps = _parse_fps(video_stream.get("r_frame_rate", "0/1"))
    if fps == 0.0:
        fps = _parse_fps(video_stream.get("avg_frame_rate", "0/1"))

    return VideoMetadata(
        id=path.stem,
        path=str(path),
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        codec=codec,
        has_audio=len(audio_streams) > 0,
    )


def extract_video_metadata(path: Path) -> VideoMetadata:
    """Extract VideoMetadata from *path* using ffprobe.

    Args:
        path: Path to the video file.

    Returns:
        Populated VideoMetadata instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        RuntimeError: If ffprobe exits with a non-zero status.
        ValueError: If the file has no video stream or missing required fields.
    """
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe not found — ensure ffmpeg is installed") from exc

    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {path} (exit {result.returncode}): {result.stderr.strip()}"
        )

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path}") from exc

    return _parse_ffprobe_output(path, data)
