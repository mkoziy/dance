"""Tests for channel video download helper functions."""

from __future__ import annotations

from pathlib import Path

from dance_dataset_builder.utils.channel_download import (
    build_output_directory,
    channel_slug_from_url,
    normalize_channel_url,
)


def test_channel_slug_uses_handle_without_at_sign() -> None:
    url = "https://www.youtube.com/@AntonPerekin/videos"

    assert channel_slug_from_url(url) == "antonperekin"


def test_channel_slug_falls_back_to_last_path_segment() -> None:
    url = "https://www.youtube.com/c/Some Channel/videos"

    assert channel_slug_from_url(url) == "some-channel"


def test_build_output_directory_uses_dot_videos_root(tmp_path: Path) -> None:
    url = "https://www.youtube.com/@AntonPerekin/videos"

    assert build_output_directory(url, root=tmp_path) == tmp_path / "antonperekin"


def test_normalize_channel_url_appends_videos_suffix() -> None:
    url = "https://www.youtube.com/@AntonPerekin"

    assert normalize_channel_url(url) == "https://www.youtube.com/@AntonPerekin/videos"
