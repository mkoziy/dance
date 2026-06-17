"""Helpers for downloading all videos from a YouTube channel."""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_CHANNEL_URL = "https://www.youtube.com/@AntonPerekin/videos"
DEFAULT_TOOLS_ROOT = Path(".tools")
DEFAULT_VIDEOS_ROOT = Path(".videos")
YT_DLP_RELEASE_BASE = "https://github.com/yt-dlp/yt-dlp/releases/latest/download"
_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


def channel_slug_from_url(channel_url: str) -> str:
    """Return a filesystem-safe channel slug derived from the channel URL."""
    parsed = urllib.parse.urlparse(channel_url)
    parts = [part for part in parsed.path.split("/") if part]
    if not parts:
        return "channel"

    candidate = parts[-1]
    if candidate == "videos" and len(parts) >= 2:
        candidate = parts[-2]
    candidate = candidate.lstrip("@")

    normalized = _NON_ALNUM_PATTERN.sub("-", candidate.lower()).strip("-")
    return normalized or "channel"


def build_output_directory(channel_url: str, root: Path = DEFAULT_VIDEOS_ROOT) -> Path:
    """Return the download directory for the given channel URL."""
    return root / channel_slug_from_url(channel_url)


def normalize_channel_url(channel_url: str) -> str:
    """Ensure the channel URL points at the videos tab."""
    parsed = urllib.parse.urlparse(channel_url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"invalid channel URL: {channel_url}")

    parts = [part for part in parsed.path.split("/") if part]
    if not parts:
        raise ValueError(f"channel URL must include a channel path: {channel_url}")
    if parts[-1] != "videos":
        parts.append("videos")

    path = "/" + "/".join(parts)
    return urllib.parse.urlunparse(parsed._replace(path=path, params="", query="", fragment=""))


def ensure_ffmpeg_available() -> None:
    """Fail fast when ffmpeg is not available on PATH."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH but was not found")


def yt_dlp_binary_name() -> str:
    """Return the yt-dlp release artifact name for the current platform."""
    system = platform.system()
    if system == "Darwin":
        return "yt-dlp_macos"
    if system == "Linux":
        return "yt-dlp_linux"
    if system == "Windows":
        return "yt-dlp.exe"
    raise RuntimeError(f"unsupported platform for yt-dlp bootstrap: {system}")


def ensure_yt_dlp(tools_root: Path = DEFAULT_TOOLS_ROOT) -> Path:
    """Download a local yt-dlp binary when it is not already present."""
    tools_root.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if platform.system() == "Windows" else ""
    destination = tools_root / f"yt-dlp{suffix}"
    if destination.exists():
        return destination

    asset_name = yt_dlp_binary_name()
    download_url = f"{YT_DLP_RELEASE_BASE}/{asset_name}"

    last_error: Exception | None = None
    for _attempt in range(2):
        tmp_path: Path | None = None
        try:
            with (
                urllib.request.urlopen(download_url) as response,
                tempfile.NamedTemporaryFile(
                    delete=False, dir=tools_root, prefix="yt-dlp-", suffix=suffix
                ) as tmp_handle,
            ):
                tmp_handle.write(response.read())
                tmp_path = Path(tmp_handle.name)
            if tmp_path is None:
                raise RuntimeError("failed to create temporary yt-dlp download")
            _make_executable(tmp_path)
            tmp_path.replace(destination)
            return destination
        except (OSError, urllib.error.URLError) as exc:
            last_error = exc
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()

    raise RuntimeError(f"failed to bootstrap yt-dlp from {download_url}: {last_error}")


def _make_executable(path: Path) -> None:
    current_mode = path.stat().st_mode
    path.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def download_channel(
    channel_url: str,
    *,
    videos_root: Path = DEFAULT_VIDEOS_ROOT,
    tools_root: Path = DEFAULT_TOOLS_ROOT,
) -> int:
    """Download all videos from the given YouTube channel."""
    normalized_url = normalize_channel_url(channel_url)
    output_dir = build_output_directory(normalized_url, root=videos_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / ".download-archive"

    ensure_ffmpeg_available()
    yt_dlp_path = ensure_yt_dlp(tools_root)

    output_template = str(output_dir / "%(title)s [%(id)s].%(ext)s")
    format_selector = (
        "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/"
        "bestvideo[height<=480]+bestaudio/"
        "best[height<=480][ext=mp4]/best[height<=480]"
    )

    command = [
        str(yt_dlp_path),
        "--ignore-errors",
        "--continue",
        "--no-overwrites",
        "--download-archive",
        str(archive_path),
        "--format",
        format_selector,
        "--merge-output-format",
        "mp4",
        "--output",
        output_template,
        normalized_url,
    ]

    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        quoted_command = " ".join(shlex_quote(part) for part in command)
        raise RuntimeError(
            f"yt-dlp failed with exit code {completed.returncode}: {quoted_command}"
        )
    return completed.returncode


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the standalone script."""
    parser = argparse.ArgumentParser(
        description="Download all videos from a YouTube channel at 480p max quality."
    )
    parser.add_argument(
        "channel_url",
        nargs="?",
        default=DEFAULT_CHANNEL_URL,
        help="YouTube channel URL. Defaults to Anton Perekin's videos tab.",
    )
    parser.add_argument(
        "--videos-root",
        type=Path,
        default=DEFAULT_VIDEOS_ROOT,
        help="Root directory for downloaded videos.",
    )
    parser.add_argument(
        "--tools-root",
        type=Path,
        default=DEFAULT_TOOLS_ROOT,
        help="Root directory for bootstrapped helper tools.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the channel download CLI."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    try:
        return download_channel(
            args.channel_url,
            videos_root=args.videos_root,
            tools_root=args.tools_root,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


def shlex_quote(value: str) -> str:
    """Return a shell-safe representation for error reporting."""
    if os.name == "nt":
        return subprocess.list2cmdline([value])
    return shlex_quote_posix(value)


def shlex_quote_posix(value: str) -> str:
    """Return a POSIX-shell-quoted string."""
    return "'" + value.replace("'", "'\"'\"'") + "'"
