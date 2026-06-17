"""Tests for stage 01 — video ingestion pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import VideoMetadata
from dance_dataset_builder.pipelines.stage_01_ingest import (
    _channel_from_path,
    _checkpoint_path,
    _manifest_path,
    _video_id_from_path,
    run_stage_01,
    validate_video,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SAMPLE_VIDEO = FIXTURES_DIR / "sample_10s.mp4"
NO_AUDIO_VIDEO = FIXTURES_DIR / "no_audio_10s.mp4"
SHORT_VIDEO = FIXTURES_DIR / "short_2s.mp4"


def _make_meta(**kwargs) -> VideoMetadata:  # type: ignore[no-untyped-def]
    defaults = {
        "id": "vid0001",
        "path": "/data/vid0001.mp4",
        "duration": 30.0,
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "codec": "h264",
        "has_audio": True,
    }
    defaults.update(kwargs)
    return VideoMetadata(**defaults)


# ---------------------------------------------------------------------------
# _channel_from_path
# ---------------------------------------------------------------------------


class TestChannelFromPath:
    def test_subfolder_returns_channel_name(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        vpath = video_root / "antonperekin" / "foo.mp4"
        assert _channel_from_path(vpath, video_root) == "antonperekin"

    def test_top_level_returns_none(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        vpath = video_root / "loose.mp4"
        assert _channel_from_path(vpath, video_root) is None

    def test_nested_subfolder_returns_first_component(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        vpath = video_root / "channel_a" / "sub" / "deep.mp4"
        assert _channel_from_path(vpath, video_root) == "channel_a"


class TestVideoIdFromPath:
    def test_top_level_uses_stem(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        vpath = video_root / "clip.mp4"
        assert _video_id_from_path(vpath, video_root) == "clip"

    def test_nested_path_includes_parent_directories(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        vpath = video_root / "channel_a" / "set_01" / "clip.mp4"
        assert _video_id_from_path(vpath, video_root) == "channel_a__set_01__clip"

    def test_invalid_characters_are_normalized(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        vpath = video_root / "channel a" / "clip 01!.mp4"
        assert _video_id_from_path(vpath, video_root) == "channel_a__clip_01"


# ---------------------------------------------------------------------------
# validate_video
# ---------------------------------------------------------------------------


class TestValidateVideo:
    def test_valid_video_returns_no_errors(self) -> None:
        meta = _make_meta()
        cfg = PipelineConfig()
        assert validate_video(meta, cfg) == []

    def test_rejects_no_audio_when_required(self) -> None:
        meta = _make_meta(has_audio=False)
        cfg = PipelineConfig()
        errors = validate_video(meta, cfg)
        assert any("audio" in e for e in errors)

    def test_accepts_no_audio_when_not_required(self) -> None:
        meta = _make_meta(has_audio=False)
        from dance_dataset_builder.config.schema import IngestionConfig

        cfg = PipelineConfig(ingestion=IngestionConfig(require_audio=False))
        errors = validate_video(meta, cfg)
        assert not any("audio" in e for e in errors)

    def test_rejects_too_short(self) -> None:
        meta = _make_meta(duration=1.0)
        cfg = PipelineConfig()
        errors = validate_video(meta, cfg)
        assert any("min" in e for e in errors)

    def test_rejects_too_long(self) -> None:
        meta = _make_meta(duration=9999.0)
        cfg = PipelineConfig()
        errors = validate_video(meta, cfg)
        assert any("max" in e for e in errors)

    def test_rejects_fps_too_low(self) -> None:
        meta = _make_meta(fps=10.0)
        cfg = PipelineConfig()
        errors = validate_video(meta, cfg)
        assert any("fps" in e for e in errors)

    def test_rejects_fps_too_high(self) -> None:
        meta = _make_meta(fps=200.0)
        cfg = PipelineConfig()
        errors = validate_video(meta, cfg)
        assert any("fps" in e for e in errors)

    def test_multiple_errors_returned(self) -> None:
        meta = _make_meta(has_audio=False, duration=1.0, fps=10.0)
        cfg = PipelineConfig()
        errors = validate_video(meta, cfg)
        assert len(errors) >= 3

    def test_boundary_duration_exactly_min(self) -> None:
        meta = _make_meta(duration=5.0)
        cfg = PipelineConfig()
        # exactly at min_duration (5.0) should pass
        errors = validate_video(meta, cfg)
        assert not any("min" in e for e in errors)

    def test_boundary_fps_exactly_min(self) -> None:
        meta = _make_meta(fps=24.0)
        cfg = PipelineConfig()
        errors = validate_video(meta, cfg)
        assert not any("fps" in e for e in errors)


# ---------------------------------------------------------------------------
# run_stage_01 — unit tests with mocked ffprobe
# ---------------------------------------------------------------------------


class TestRunStage01:
    def _valid_meta(self, video_path: Path) -> VideoMetadata:
        return VideoMetadata(
            id=video_path.stem,
            path=str(video_path),
            duration=30.0,
            width=1920,
            height=1080,
            fps=30.0,
            codec="h264",
            has_audio=True,
        )

    def test_writes_manifest_jsonl(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir()
        vpath = video_root / "clip.mp4"
        vpath.touch()
        output_root = tmp_path / "output"

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            return_value=self._valid_meta(vpath),
        ):
            result = run_stage_01(PipelineConfig(), video_root, output_root)

        manifest = _manifest_path(output_root)
        assert manifest.exists()
        lines = [line for line in manifest.read_text().splitlines() if line.strip()]
        assert len(lines) == 1
        assert len(result) == 1

    def test_subfolder_videos_with_same_stem_get_distinct_ids(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        first = video_root / "channel_a" / "clip.mp4"
        second = video_root / "channel_b" / "clip.mp4"
        first.parent.mkdir(parents=True)
        second.parent.mkdir(parents=True)
        first.touch()
        second.touch()
        output_root = tmp_path / "output"

        def _meta_for_path(video_path: Path) -> VideoMetadata:
            return self._valid_meta(video_path)

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            side_effect=_meta_for_path,
        ):
            result = run_stage_01(PipelineConfig(), video_root, output_root)

        ids = [meta.id for meta in result]
        assert ids == ["channel_a__clip", "channel_b__clip"]
        assert len(set(ids)) == 2

    def test_writes_checkpoint_sentinel(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir()
        (video_root / "clip.mp4").touch()
        output_root = tmp_path / "output"

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            return_value=self._valid_meta(video_root / "clip.mp4"),
        ):
            run_stage_01(PipelineConfig(), video_root, output_root)

        assert _checkpoint_path(output_root).exists()

    def test_skips_when_checkpoint_exists(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir()
        output_root = tmp_path / "output"

        # Write sentinel and a manifest with one record
        sentinel = _checkpoint_path(output_root)
        sentinel.parent.mkdir(parents=True)
        sentinel.touch()
        manifest = _manifest_path(output_root)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        meta = self._valid_meta(video_root / "clip.mp4")
        manifest.write_bytes(meta.model_dump_json_bytes() + b"\n")

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata"
        ) as mock_extract:
            result = run_stage_01(PipelineConfig(), video_root, output_root)
            mock_extract.assert_not_called()

        assert len(result) == 1

    def test_force_reruns_despite_checkpoint(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir()
        vpath = video_root / "clip.mp4"
        vpath.touch()
        output_root = tmp_path / "output"

        sentinel = _checkpoint_path(output_root)
        sentinel.parent.mkdir(parents=True)
        sentinel.touch()

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            return_value=self._valid_meta(vpath),
        ) as mock_extract:
            run_stage_01(PipelineConfig(), video_root, output_root, force=True)
            mock_extract.assert_called_once()

    def test_rejects_invalid_videos(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir()
        vpath = video_root / "clip.mp4"
        vpath.touch()
        output_root = tmp_path / "output"

        bad_meta = VideoMetadata(
            id="clip",
            path=str(vpath),
            duration=1.0,  # too short
            width=320,
            height=240,
            fps=30.0,
            codec="h264",
            has_audio=True,
        )

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            return_value=bad_meta,
        ):
            result = run_stage_01(PipelineConfig(), video_root, output_root)

        assert result == []

    def test_handles_ffprobe_error_gracefully(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir()
        (video_root / "corrupt.mp4").touch()
        output_root = tmp_path / "output"

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            side_effect=RuntimeError("ffprobe failed"),
        ):
            result = run_stage_01(PipelineConfig(), video_root, output_root)

        assert result == []
        # Stage still writes sentinel and empty manifest
        assert _checkpoint_path(output_root).exists()

    def test_subfolder_video_gets_channel_set(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        channel_dir = video_root / "antonperekin"
        channel_dir.mkdir(parents=True)
        vpath = channel_dir / "clip.mp4"
        vpath.touch()
        output_root = tmp_path / "output"

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            return_value=self._valid_meta(vpath),
        ):
            result = run_stage_01(PipelineConfig(), video_root, output_root)

        assert len(result) == 1
        assert result[0].channel == "antonperekin"

    def test_top_level_video_has_no_channel(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir()
        vpath = video_root / "loose.mp4"
        vpath.touch()
        output_root = tmp_path / "output"

        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            return_value=self._valid_meta(vpath),
        ):
            result = run_stage_01(PipelineConfig(), video_root, output_root)

        assert len(result) == 1
        assert result[0].channel is None

    def test_manifest_round_trip(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir()
        vpath = video_root / "clip.mp4"
        vpath.touch()
        output_root = tmp_path / "output"

        original = self._valid_meta(vpath)
        with patch(
            "dance_dataset_builder.pipelines.stage_01_ingest.extract_video_metadata",
            return_value=original,
        ):
            first_run = run_stage_01(PipelineConfig(), video_root, output_root)

        # Second run loads from manifest
        second_run = run_stage_01(PipelineConfig(), video_root, output_root)

        assert len(first_run) == 1
        assert len(second_run) == 1
        assert second_run[0].id == first_run[0].id
        assert second_run[0].duration == first_run[0].duration


# ---------------------------------------------------------------------------
# Integration test — real fixture video
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not SAMPLE_VIDEO.exists(), reason="fixture video not present"
)
class TestStage01Integration:
    def test_integration_fixture_video(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        result = run_stage_01(PipelineConfig(), SAMPLE_VIDEO.parent, output_root)

        # sample_10s.mp4 should be accepted; no_audio and short may be rejected
        sample = next((m for m in result if m.id == "sample_10s"), None)
        assert sample is not None
        assert sample.has_audio is True
        assert sample.duration == pytest.approx(10.0, abs=0.5)
        assert sample.fps == pytest.approx(30.0, rel=0.05)

        manifest = _manifest_path(output_root)
        assert manifest.exists()
        sentinel = _checkpoint_path(output_root)
        assert sentinel.exists()

    def test_integration_manifest_fields_valid(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        run_stage_01(PipelineConfig(), SAMPLE_VIDEO.parent, output_root)

        manifest = _manifest_path(output_root)
        lines = [line.strip() for line in manifest.read_text().splitlines() if line.strip()]
        for line in lines:
            record = json.loads(line)
            assert "id" in record
            assert "duration" in record
            assert "has_audio" in record
            assert "fps" in record
