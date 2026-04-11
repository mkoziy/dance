"""Recursive video file scanner."""

from __future__ import annotations

from pathlib import Path


def scan_videos(root: Path, extensions: list[str]) -> list[Path]:
    """Recursively scan *root* for video files with the given *extensions*.

    Args:
        root: Directory to search (searched recursively).
        extensions: List of file extensions to include, e.g. [".mp4", ".mov"].
            Extensions are matched case-insensitively.

    Returns:
        Sorted list of matching paths.

    Raises:
        NotADirectoryError: If *root* does not exist or is not a directory.
    """
    if not root.exists():
        raise NotADirectoryError(f"Video root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Video root is not a directory: {root}")

    lower_exts = {ext.lower() for ext in extensions}
    found: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in lower_exts:
            found.append(path)

    return sorted(found)
