"""Tests for pipelines/stage_02_audio.py — audio extraction stage."""

from __future__ import annotations

import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import AudioFeatures, VideoMetadata
from dance_dataset_builder.pipelines.stage_02_audio import (
    _checkpoint_path,
    _index_path,
    process_video_audio,
    run_stage_02,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SAMPLE_VIDEO = FIXTURES_DIR / "sample_10s.mp4"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_video_meta(path: Path, video_id: str = "vid0001") -> VideoMetadata:
    return VideoMetadata(
        id=video_id,
        path=str(path),
        duration=10.0,
        width=640,
        height=480,
        fps=30.0,
        codec="h264",
        has_audio=True,
    )


def _make_audio_features(video_id: str = "vid0001", mel_path: str = "/tmp/mel.npy") -> AudioFeatures:
    return AudioFeatures(
        video_id=video_id,
        sample_rate=22050,
        duration=10.0,
        bpm=120.0,
        beat_timestamps=[0.5 * i for i in range(20)],
        mel_path=mel_path,
    )


def _write_dummy_wav(path: Path, duration: float = 5.0, sr: int = 22050) -> None:
    n_samples = int(sr * duration)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, 2 * np.pi * 440 * duration, n_samples, endpoint=False)
    samples = (np.sin(t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


# ---------------------------------------------------------------------------
# Unit tests — checkpoint behaviour
# ---------------------------------------------------------------------------


class TestRunStage02Checkpoints:
    def _stub_process(
        self, manifest: list[VideoMetadata], config: PipelineConfig, output_root: Path
    ) -> AudioFeatures:
        return _make_audio_features(manifest[0].id)

    def test_skips_when_checkpoint_exists(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        sentinel = _checkpoint_path(output_root)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()
        index_file = _index_path(output_root)
        index_file.parent.mkdir(parents=True, exist_ok=True)
        af = _make_audio_features()
        index_file.write_bytes(af.model_dump_json_bytes() + b"\n")

        with patch(
            "dance_dataset_builder.pipelines.stage_02_audio.process_video_audio"
        ) as mock_proc:
            result = run_stage_02(PipelineConfig(), [_make_video_meta(tmp_path / "v.mp4")], output_root)
            mock_proc.assert_not_called()

        assert len(result) == 1

    def test_force_reruns_despite_checkpoint(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        sentinel = _checkpoint_path(output_root)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()

        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_02_audio.process_video_audio",
            return_value=_make_audio_features(),
        ) as mock_proc:
            run_stage_02(PipelineConfig(), [meta], output_root, force=True)
            mock_proc.assert_called_once()

    def test_writes_checkpoint_sentinel(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_02_audio.process_video_audio",
            return_value=_make_audio_features(),
        ):
            run_stage_02(PipelineConfig(), [meta], output_root)

        assert _checkpoint_path(output_root).exists()

    def test_writes_index_jsonl(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_02_audio.process_video_audio",
            return_value=_make_audio_features(),
        ):
            run_stage_02(PipelineConfig(), [meta], output_root)

        index = _index_path(output_root)
        assert index.exists()
        lines = [line.strip() for line in index.read_text().splitlines() if line.strip()]
        assert len(lines) == 1

    def test_empty_manifest_produces_empty_index(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        result = run_stage_02(PipelineConfig(), [], output_root)
        assert result == []
        assert _index_path(output_root).exists()

    def test_failed_extraction_skipped_not_fatal(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_02_audio.process_video_audio",
            return_value=None,
        ):
            result = run_stage_02(PipelineConfig(), [meta], output_root)

        assert result == []
        assert _checkpoint_path(output_root).exists()

    def test_index_round_trip(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)
        af = _make_audio_features()

        with patch(
            "dance_dataset_builder.pipelines.stage_02_audio.process_video_audio",
            return_value=af,
        ):
            first = run_stage_02(PipelineConfig(), [meta], output_root)

        # Second call loads from index
        second = run_stage_02(PipelineConfig(), [meta], output_root)

        assert len(first) == 1
        assert len(second) == 1
        assert second[0].video_id == first[0].video_id
        assert second[0].bpm == first[0].bpm


class TestProcessVideoAudio:
    def test_populates_downbeats_and_phrase_length(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        video_path = tmp_path / "video.mp4"
        video_path.touch()
        video_meta = _make_video_meta(video_path)
        config = PipelineConfig()
        waveform = np.linspace(-0.5, 0.5, config.audio.sample_rate, dtype=np.float32)

        with (
            patch("dance_dataset_builder.pipelines.stage_02_audio.extract_wav"),
            patch(
                "dance_dataset_builder.pipelines.stage_02_audio.load_waveform",
                return_value=waveform,
            ),
            patch(
                "dance_dataset_builder.pipelines.stage_02_audio.compute_mel_spectrogram",
                return_value=np.zeros((8, config.beat_tracking.n_mel_bins), dtype=np.float32),
            ),
            patch(
                "dance_dataset_builder.pipelines.stage_02_audio.compute_beat_features",
                return_value={"bpm": 120.0, "beat_timestamps": [0.0, 0.5, 1.0, 1.5]},
            ),
            patch(
                "dance_dataset_builder.pipelines.stage_02_audio.compute_downbeat_features",
                return_value={"downbeat_timestamps": [0.0, 2.0, 4.0]},
            ),
            patch(
                "dance_dataset_builder.pipelines.stage_02_audio.detect_phrase_length",
                return_value=8,
            ),
        ):
            result = process_video_audio(video_meta, config, output_root)

        assert result is not None
        assert result.downbeat_timestamps == [0.0, 2.0, 4.0]
        assert result.bars_per_phrase == 8

    def test_falls_back_gracefully_when_downbeats_are_unavailable(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        video_path = tmp_path / "video.mp4"
        video_path.touch()
        video_meta = _make_video_meta(video_path)
        config = PipelineConfig()
        config.segmentation.phrase_detection_fallback_bars = 6
        waveform = np.array([], dtype=np.float32)

        with (
            patch("dance_dataset_builder.pipelines.stage_02_audio.extract_wav"),
            patch(
                "dance_dataset_builder.pipelines.stage_02_audio.load_waveform",
                return_value=waveform,
            ),
            patch(
                "dance_dataset_builder.pipelines.stage_02_audio.compute_mel_spectrogram",
                return_value=np.zeros((1, config.beat_tracking.n_mel_bins), dtype=np.float32),
            ),
            patch(
                "dance_dataset_builder.pipelines.stage_02_audio.compute_beat_features",
                return_value={"bpm": 0.0, "beat_timestamps": []},
            ),
        ):
            result = process_video_audio(video_meta, config, output_root)

        assert result is not None
        assert result.downbeat_timestamps == []
        assert result.bars_per_phrase == 6


# ---------------------------------------------------------------------------
# Integration test — real fixture video
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SAMPLE_VIDEO.exists(), reason="fixture video not present")
class TestStage02Integration:
    def test_extracts_audio_from_fixture(self, tmp_path: Path) -> None:
        from dance_dataset_builder.pipelines.stage_01_ingest import run_stage_01

        output_root = tmp_path / "output"
        config = PipelineConfig()

        manifest = run_stage_01(config, SAMPLE_VIDEO.parent, output_root, force=True)
        sample_manifest = [m for m in manifest if m.id == "sample_10s"]
        assert sample_manifest, "sample_10s not found in manifest"

        results = run_stage_02(config, sample_manifest, output_root)

        assert len(results) == 1
        af = results[0]
        assert af.video_id == "sample_10s"
        assert isinstance(af.bpm, float) and af.bpm >= 0.0
        assert af.duration == pytest.approx(10.0, abs=1.0)
        assert isinstance(af.beat_timestamps, list)

        # Verify mel npy written
        mel_path = Path(af.mel_path)
        assert mel_path.exists()
        mel = np.load(mel_path)
        assert mel.ndim == 2
        assert mel.shape[1] == 128

        # Verify WAV written
        from dance_dataset_builder.pipelines.stage_02_audio import _wav_path
        wav = _wav_path(output_root, "sample_10s")
        assert wav.exists()
        with wave.open(str(wav)) as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 22050

        # Verify sentinel and index
        assert _checkpoint_path(output_root).exists()
        assert _index_path(output_root).exists()
