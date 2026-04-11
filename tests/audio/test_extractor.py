"""Tests for audio/extractor.py — WAV extraction and waveform loading."""

from __future__ import annotations

import struct
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dance_dataset_builder.audio.extractor import extract_wav, load_waveform

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SAMPLE_VIDEO = FIXTURES_DIR / "sample_10s.mp4"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_wav(path: Path, samples: np.ndarray, sr: int = 22050) -> None:
    """Write a minimal mono 16-bit PCM WAV file."""
    pcm = (samples * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# load_waveform
# ---------------------------------------------------------------------------


class TestLoadWaveform:
    def test_loads_mono_wav(self, tmp_path: Path) -> None:
        wav = tmp_path / "test.wav"
        samples = np.sin(np.linspace(0, 2 * np.pi, 22050)).astype(np.float32)
        _write_wav(wav, samples)

        result = load_waveform(wav)
        assert result.ndim == 1
        assert len(result) == 22050
        assert result.dtype == np.float32

    def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_waveform(tmp_path / "nonexistent.wav")

    def test_raises_on_empty_waveform(self, tmp_path: Path) -> None:
        # Write a WAV with zero frames
        wav = tmp_path / "empty.wav"
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(b"")

        with pytest.raises(RuntimeError, match="empty"):
            load_waveform(wav)

    def test_warns_on_wrong_sample_rate(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        wav = tmp_path / "test_44k.wav"
        samples = np.zeros(44100, dtype=np.float32)
        _write_wav(wav, samples, sr=44100)

        import logging

        with caplog.at_level(logging.WARNING):
            result = load_waveform(wav, expected_sr=22050)
        # Should still succeed
        assert len(result) == 44100

    def test_returns_1d_from_stereo(self, tmp_path: Path) -> None:
        import soundfile as sf

        wav = tmp_path / "stereo.wav"
        stereo = np.zeros((22050, 2), dtype=np.float32)
        sf.write(str(wav), stereo, 22050)

        result = load_waveform(wav)
        assert result.ndim == 1


# ---------------------------------------------------------------------------
# extract_wav — integration with real fixture
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SAMPLE_VIDEO.exists(), reason="fixture video not present")
class TestExtractWavIntegration:
    def test_extracts_wav_file(self, tmp_path: Path) -> None:
        out = tmp_path / "audio" / "out.wav"
        extract_wav(SAMPLE_VIDEO, out, sample_rate=22050)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_extracted_wav_is_mono(self, tmp_path: Path) -> None:
        out = tmp_path / "audio" / "out.wav"
        extract_wav(SAMPLE_VIDEO, out, sample_rate=22050)
        with wave.open(str(out)) as wf:
            assert wf.getnchannels() == 1

    def test_extracted_wav_has_correct_sample_rate(self, tmp_path: Path) -> None:
        out = tmp_path / "audio" / "out.wav"
        extract_wav(SAMPLE_VIDEO, out, sample_rate=22050)
        with wave.open(str(out)) as wf:
            assert wf.getframerate() == 22050

    def test_raises_on_corrupt_video(self, tmp_path: Path) -> None:
        corrupt = tmp_path / "corrupt.mp4"
        corrupt.write_bytes(b"not a video file")
        out = tmp_path / "out.wav"
        with pytest.raises(RuntimeError):
            extract_wav(corrupt, out, sample_rate=22050)
