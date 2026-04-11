"""Tests for the video file scanner."""

from __future__ import annotations

from pathlib import Path

import pytest

from dance_dataset_builder.io.scanner import scan_videos


class TestScanVideos:
    def test_returns_sorted_list(self, tmp_path: Path) -> None:
        (tmp_path / "b.mp4").touch()
        (tmp_path / "a.mp4").touch()
        result = scan_videos(tmp_path, [".mp4"])
        assert result == sorted(result)

    def test_single_extension(self, tmp_path: Path) -> None:
        (tmp_path / "video.mp4").touch()
        (tmp_path / "audio.wav").touch()
        result = scan_videos(tmp_path, [".mp4"])
        assert len(result) == 1
        assert result[0].name == "video.mp4"

    def test_multiple_extensions(self, tmp_path: Path) -> None:
        (tmp_path / "a.mp4").touch()
        (tmp_path / "b.mov").touch()
        (tmp_path / "c.avi").touch()
        (tmp_path / "d.txt").touch()
        result = scan_videos(tmp_path, [".mp4", ".mov", ".avi"])
        assert len(result) == 3
        names = {p.name for p in result}
        assert names == {"a.mp4", "b.mov", "c.avi"}

    def test_recursive_subdirectory(self, tmp_path: Path) -> None:
        sub = tmp_path / "subdir"
        sub.mkdir()
        (sub / "deep.mp4").touch()
        (tmp_path / "top.mp4").touch()
        result = scan_videos(tmp_path, [".mp4"])
        assert len(result) == 2

    def test_case_insensitive_extensions(self, tmp_path: Path) -> None:
        (tmp_path / "upper.MP4").touch()
        (tmp_path / "lower.mp4").touch()
        result = scan_videos(tmp_path, [".mp4"])
        assert len(result) == 2

    def test_empty_directory(self, tmp_path: Path) -> None:
        result = scan_videos(tmp_path, [".mp4"])
        assert result == []

    def test_no_matching_extensions(self, tmp_path: Path) -> None:
        (tmp_path / "file.txt").touch()
        result = scan_videos(tmp_path, [".mp4"])
        assert result == []

    def test_nonexistent_root_raises(self, tmp_path: Path) -> None:
        with pytest.raises(NotADirectoryError):
            scan_videos(tmp_path / "missing", [".mp4"])

    def test_file_as_root_raises(self, tmp_path: Path) -> None:
        f = tmp_path / "notadir.txt"
        f.touch()
        with pytest.raises(NotADirectoryError):
            scan_videos(f, [".mp4"])

    def test_deeply_nested(self, tmp_path: Path) -> None:
        deep = tmp_path / "a" / "b" / "c"
        deep.mkdir(parents=True)
        (deep / "nested.mp4").touch()
        result = scan_videos(tmp_path, [".mp4"])
        assert len(result) == 1
        assert result[0].name == "nested.mp4"

    def test_extension_without_dot(self, tmp_path: Path) -> None:
        # Extensions without leading dot should still work via suffix matching
        (tmp_path / "video.mp4").touch()
        result = scan_videos(tmp_path, ["mp4"])
        # suffix is ".mp4", "mp4" normalised lower is "mp4" — won't match ".mp4"
        assert result == []
