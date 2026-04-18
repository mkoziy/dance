from __future__ import annotations

from pathlib import Path

import numpy as np

from dance_dataset_builder.review.server import Response, _write_handler_response, create_review_app


def _write_manifest(output_root: Path) -> None:
    manifest_path = output_root / "dataset" / "metadata.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        '{"segment_id":"seg1","video_id":"vid1","time_start":0.0,"time_end":1.0,"bpm":120.0,'
        '"beat_timestamps":[0.0],"mel_path":"output/features/audio/seg1.npy",'
        '"pose_raw_path":"output/poses/raw/seg1.npy","pose_norm_path":"output/poses/normalized/seg1.npy",'
        '"cluster_id":2,"split":"train"}\n',
        encoding="utf-8",
    )


def _write_assets(output_root: Path) -> None:
    mel_path = output_root / "features" / "audio" / "seg1.npy"
    pose_path = output_root / "poses" / "normalized" / "seg1.npy"
    audio_path = output_root / "audio" / "vid1.wav"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.zeros((2, 3), dtype=np.float32))
    np.save(pose_path, np.zeros((2, 3, 3), dtype=np.float32))
    audio_path.write_bytes(b"RIFFdemo")


def test_segment_detail_endpoint_returns_record_and_asset_panel_states(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/segments/seg1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["record"]["segment_id"] == "seg1"
    assert payload["assets"]["mel"]["error"] is None
    assert payload["assets"]["pose"]["error"] is None



def test_audio_endpoint_serves_wav_payload_for_segment(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/audio/seg1")

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "audio/wav"
    assert response.body == b"RIFFdemo"


def test_root_serves_review_app_shell(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/")

    assert response.status_code == 200
    assert "Segment Viewer" in response.text
    assert "Save review" not in response.text
    assert "Apply" not in response.text
    assert 'id="filters-form"' not in response.text
    assert 'id="review-form"' not in response.text
    assert 'data-status="approved"' not in response.text


def test_write_handler_response_ignores_broken_pipe() -> None:
    events: list[object] = []

    class BrokenPipeWriter:
        def write(self, _body: bytes) -> None:
            raise BrokenPipeError(32, "Broken pipe")

    class StubHandler:
        wfile = BrokenPipeWriter()

        def send_response(self, status_code: int) -> None:
            events.append(("status", status_code))

        def send_header(self, key: str, value: str) -> None:
            events.append(("header", key, value))

        def end_headers(self) -> None:
            events.append("end_headers")

    _write_handler_response(
        StubHandler(),
        Response(
            status_code=200,
            body=b"demo",
            headers={"Content-Type": "text/plain; charset=utf-8"},
        ),
    )

    assert events == [
        ("status", 200),
        ("header", "Content-Type", "text/plain; charset=utf-8"),
        "end_headers",
    ]
