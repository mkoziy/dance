"""Tests for the ffprobe metadata extractor."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from dance_dataset_builder.io.ffprobe import (
    _parse_ffprobe_output,
    _parse_fps,
    extract_video_metadata,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SAMPLE_VIDEO = FIXTURES_DIR / "sample_10s.mp4"
NO_AUDIO_VIDEO = FIXTURES_DIR / "no_audio_10s.mp4"

FFPROBE_JSON_WITH_AUDIO = {
    "streams": [
        {
            "index": 0,
            "codec_name": "h264",
            "codec_type": "video",
            "width": 1920,
            "height": 1080,
            "r_frame_rate": "30000/1001",
            "avg_frame_rate": "30000/1001",
            "duration": "60.0",
        },
        {
            "index": 1,
            "codec_name": "aac",
            "codec_type": "audio",
        },
    ],
    "format": {
        "duration": "60.033",
        "size": "123456",
    },
}

FFPROBE_JSON_NO_AUDIO = {
    "streams": [
        {
            "index": 0,
            "codec_name": "h264",
            "codec_type": "video",
            "width": 640,
            "height": 480,
            "r_frame_rate": "25/1",
            "avg_frame_rate": "25/1",
            "duration": "30.0",
        }
    ],
    "format": {
        "duration": "30.0",
    },
}


# ---------------------------------------------------------------------------
# _parse_fps
# ---------------------------------------------------------------------------


class TestParseFps:
    def test_integer_string(self) -> None:
        assert _parse_fps("30") == pytest.approx(30.0)

    def test_fractional(self) -> None:
        assert _parse_fps("30000/1001") == pytest.approx(29.97, rel=1e-3)

    def test_zero_denominator(self) -> None:
        assert _parse_fps("30/0") == 0.0

    def test_simple_fraction(self) -> None:
        assert _parse_fps("24/1") == pytest.approx(24.0)


# ---------------------------------------------------------------------------
# _parse_ffprobe_output
# ---------------------------------------------------------------------------


class TestParseFFprobeOutput:
    def test_basic_with_audio(self, tmp_path: Path) -> None:
        path = tmp_path / "test.mp4"
        meta = _parse_ffprobe_output(path, FFPROBE_JSON_WITH_AUDIO)

        assert meta.id == "test"
        assert meta.path == str(path)
        assert meta.duration == pytest.approx(60.033)
        assert meta.width == 1920
        assert meta.height == 1080
        assert meta.fps == pytest.approx(29.97, rel=1e-3)
        assert meta.codec == "h264"
        assert meta.has_audio is True

    def test_no_audio_stream(self, tmp_path: Path) -> None:
        path = tmp_path / "silent.mp4"
        meta = _parse_ffprobe_output(path, FFPROBE_JSON_NO_AUDIO)
        assert meta.has_audio is False
        assert meta.fps == pytest.approx(25.0)

    def test_no_video_stream_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "audio_only.mp3"
        data = {
            "streams": [{"codec_type": "audio", "codec_name": "mp3"}],
            "format": {"duration": "10.0"},
        }
        with pytest.raises(ValueError, match="No video stream"):
            _parse_ffprobe_output(path, data)

    def test_missing_duration_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "nodur.mp4"
        data = {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 320,
                    "height": 240,
                    "r_frame_rate": "30/1",
                    "avg_frame_rate": "30/1",
                }
            ],
            "format": {},
        }
        with pytest.raises(ValueError, match="duration"):
            _parse_ffprobe_output(path, data)

    def test_falls_back_to_avg_frame_rate_when_r_is_zero(self, tmp_path: Path) -> None:
        path = tmp_path / "test.mp4"
        data = {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 320,
                    "height": 240,
                    "r_frame_rate": "0/0",
                    "avg_frame_rate": "25/1",
                    "duration": "10.0",
                }
            ],
            "format": {"duration": "10.0"},
        }
        meta = _parse_ffprobe_output(path, data)
        assert meta.fps == pytest.approx(25.0)

    def test_stem_used_as_id(self, tmp_path: Path) -> None:
        path = tmp_path / "vid0042.mp4"
        meta = _parse_ffprobe_output(path, FFPROBE_JSON_WITH_AUDIO)
        assert meta.id == "vid0042"


# ---------------------------------------------------------------------------
# extract_video_metadata — unit tests with mocked subprocess
# ---------------------------------------------------------------------------


class TestExtractVideoMetadata:
    def _make_mock_result(self, data: dict) -> MagicMock:  # type: ignore[type-arg]
        m = MagicMock()
        m.returncode = 0
        m.stdout = json.dumps(data)
        m.stderr = ""
        return m

    def test_calls_ffprobe_with_correct_args(self, tmp_path: Path) -> None:
        path = tmp_path / "video.mp4"
        path.touch()
        mock_result = self._make_mock_result(FFPROBE_JSON_WITH_AUDIO)

        with patch("subprocess.run", return_value=mock_result) as mock_run:
            extract_video_metadata(path)

        cmd = mock_run.call_args[0][0]
        assert "ffprobe" in cmd
        assert "-show_streams" in cmd
        assert "-show_format" in cmd
        assert str(path) in cmd

    def test_returns_video_metadata(self, tmp_path: Path) -> None:
        path = tmp_path / "clip.mp4"
        path.touch()
        mock_result = self._make_mock_result(FFPROBE_JSON_WITH_AUDIO)

        with patch("subprocess.run", return_value=mock_result):
            meta = extract_video_metadata(path)

        assert meta.has_audio is True
        assert meta.width == 1920

    def test_nonzero_returncode_raises_runtime_error(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.mp4"
        path.touch()
        m = MagicMock()
        m.returncode = 1
        m.stdout = ""
        m.stderr = "error reading"

        with patch("subprocess.run", return_value=m), pytest.raises(
            RuntimeError, match="ffprobe failed"
        ):
            extract_video_metadata(path)

    def test_invalid_json_raises_runtime_error(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.mp4"
        path.touch()
        m = MagicMock()
        m.returncode = 0
        m.stdout = "not json"
        m.stderr = ""

        with patch("subprocess.run", return_value=m), pytest.raises(
            RuntimeError, match="invalid JSON"
        ):
            extract_video_metadata(path)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            extract_video_metadata(tmp_path / "missing.mp4")

    def test_ffprobe_not_installed_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "video.mp4"
        path.touch()

        with patch(
            "subprocess.run", side_effect=FileNotFoundError("ffprobe")
        ), pytest.raises(RuntimeError, match="ffprobe not found"):
            extract_video_metadata(path)


# ---------------------------------------------------------------------------
# Integration test — real ffprobe on fixture file
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not SAMPLE_VIDEO.exists(), reason="fixture video not present"
)
class TestRealFFprobe:
    def test_fixture_video_has_audio(self) -> None:
        meta = extract_video_metadata(SAMPLE_VIDEO)
        assert meta.has_audio is True

    def test_fixture_video_dimensions(self) -> None:
        meta = extract_video_metadata(SAMPLE_VIDEO)
        assert meta.width == 320
        assert meta.height == 240

    def test_fixture_video_duration(self) -> None:
        meta = extract_video_metadata(SAMPLE_VIDEO)
        assert meta.duration == pytest.approx(10.0, abs=0.1)

    def test_fixture_video_fps(self) -> None:
        meta = extract_video_metadata(SAMPLE_VIDEO)
        assert meta.fps == pytest.approx(30.0, rel=0.01)

    def test_fixture_video_codec(self) -> None:
        meta = extract_video_metadata(SAMPLE_VIDEO)
        assert meta.codec == "h264"

    def test_fixture_video_id_is_stem(self) -> None:
        meta = extract_video_metadata(SAMPLE_VIDEO)
        assert meta.id == "sample_10s"

    @pytest.mark.skipif(
        not NO_AUDIO_VIDEO.exists(), reason="no-audio fixture not present"
    )
    def test_no_audio_fixture(self) -> None:
        meta = extract_video_metadata(NO_AUDIO_VIDEO)
        assert meta.has_audio is False
