from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from dance_dataset_builder.domain.models import AbsoluteTrajectory, TrainingSample
from dance_dataset_builder.review.server import Response, _write_handler_response, create_review_app


def _write_manifest(output_root: Path) -> None:
    _write_manifest_for_segment(output_root, "seg1")


def _write_manifest_for_segment(output_root: Path, segment_id: str) -> None:
    manifest_path = output_root / "dataset" / "metadata.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        f'{{"segment_id":"{segment_id}","video_id":"vid1","time_start":0.0,"time_end":1.0,"bpm":120.0,'
        f'"beat_timestamps":[0.0],"mel_path":"output/features/audio/{segment_id}.npy",'
        f'"pose_raw_path":"output/poses/raw/{segment_id}.npy","pose_norm_path":"output/poses/normalized/{segment_id}.npy",'
        '"cluster_id":2,"split":"train"}\n',
        encoding="utf-8",
    )


def _write_wav(path: Path, *, sample_rate: int = 8000, duration_seconds: float = 3.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = int(sample_rate * duration_seconds)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frame_count)


def _write_assets(output_root: Path, *, include_pose: bool = True) -> None:
    _write_assets_for_segment(output_root, "seg1", include_pose=include_pose)


def _write_assets_for_segment(output_root: Path, segment_id: str, *, include_pose: bool = True) -> None:
    mel_path = output_root / "features" / "audio" / f"{segment_id}.npy"
    pose_path = output_root / "poses" / "normalized" / f"{segment_id}.npy"
    audio_path = output_root / "audio" / "vid1.wav"
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, np.zeros((4, 3), dtype=np.float32))
    if include_pose:
        pose_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(pose_path, np.zeros((4, 3, 3), dtype=np.float32))
    _write_wav(audio_path)


def _write_eval_artifacts(output_root: Path, *, split: str = "val") -> None:
    training_root = output_root / "training"
    (training_root / "audio_context").mkdir(parents=True, exist_ok=True)
    (training_root / "pose_history").mkdir(parents=True, exist_ok=True)
    (training_root / "pose_target").mkdir(parents=True, exist_ok=True)
    eval_root = output_root / "models" / "mobile_baseline" / "eval" / split
    (eval_root / "predictions").mkdir(parents=True, exist_ok=True)
    (eval_root / "targets").mkdir(parents=True, exist_ok=True)

    audio_context_path = training_root / "audio_context" / "sample0.npy"
    pose_history_path = training_root / "pose_history" / "sample0.npy"
    pose_target_path = training_root / "pose_target" / "sample0.npy"
    prediction_path = eval_root / "predictions" / "sample0.npy"
    target_copy_path = eval_root / "targets" / "sample0.npy"
    np.save(audio_context_path, np.zeros((8, 3), dtype=np.float32))
    np.save(pose_history_path, np.zeros((20, 33, 3), dtype=np.float32))
    np.save(pose_target_path, np.ones((20, 33, 3), dtype=np.float32))
    np.save(prediction_path, np.full((20, 33, 3), 2.0, dtype=np.float32))
    np.save(target_copy_path, np.ones((20, 33, 3), dtype=np.float32))

    sample = TrainingSample(
        sample_id="sample0",
        segment_id="seg1",
        video_id="vid1",
        split=split,
        audio_start_time=0.0,
        audio_end_time=2.0,
        target_start_time=2.0,
        target_end_time=3.0,
        bpm=120.0,
        beat_timestamps=[0.5, 1.0],
        audio_context_path=str(audio_context_path),
        pose_history_path=str(pose_history_path),
        pose_target_path=str(pose_target_path),
    )
    (training_root / "metadata.jsonl").write_bytes(sample.model_dump_json_bytes() + b"\n")
    metrics = {
        "split": split,
        "checkpoint_path": str(output_root / "models" / "mobile_baseline" / "best_model.pt"),
        "num_samples": 1,
        "mean_mae": 0.1,
        "mean_velocity_mae": 0.05,
        "samples": [
            {
                "sample_id": "sample0",
                "prediction_path": str(prediction_path),
                "target_path": str(target_copy_path),
                "mae": 0.1,
                "velocity_mae": 0.05,
            }
        ],
    }
    (eval_root / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_segment_detail_endpoint_returns_record_and_asset_panel_states(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/segments/seg1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["record"]["segment_id"] == "seg1"
    assert payload["audio"]["clip_url"] == "/api/audio/seg1/clip"
    assert payload["audio"]["context_url"] == "/api/audio/seg1/context"
    assert payload["audio"]["duration"] == 1.0
    assert payload["audio"]["time_start"] == 0.0
    assert payload["audio"]["time_end"] == 1.0
    assert payload["assets"]["mel"]["error"] is None
    assert payload["assets"]["mel"]["seconds_per_column"] == 0.25
    assert payload["assets"]["mel"]["display_values"] is not None
    assert payload["assets"]["pose"]["error"] is None
    assert payload["assets"]["pose"]["fps"] == 4.0
    assert payload["assets"]["pose"]["duration"] == 1.0



def test_audio_endpoint_serves_wav_payload_for_segment(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/audio/seg1")

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "audio/wav"
    assert response.body.startswith(b"RIFF")
    assert response.headers["Accept-Ranges"] == "bytes"


def test_audio_endpoint_supports_byte_ranges_for_browser_seeking(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/audio/seg1/context", headers={"Range": "bytes=0-127"})

    assert response.status_code == 206
    assert response.headers["Content-Type"] == "audio/wav"
    assert response.headers["Accept-Ranges"] == "bytes"
    assert response.headers["Content-Range"].startswith("bytes 0-127/")
    assert response.headers["Content-Length"] == "128"
    assert len(response.body) == 128
    assert response.body[:4] == b"RIFF"


def test_segment_detail_endpoint_keeps_panel_local_errors(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root, include_pose=False)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/segments/seg1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["audio"]["clip_url"] == "/api/audio/seg1/clip"
    assert payload["assets"]["mel"]["error"] is None
    assert "Missing pose array" in payload["assets"]["pose"]["error"]


def test_segment_detail_endpoint_returns_not_found_for_missing_segment(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/segments/missing")

    assert response.status_code == 404
    assert response.json() == {"error": "segment not found"}


def test_segment_detail_endpoint_decodes_percent_encoded_segment_id(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    segment_id = "занятия от MaDDance Studio ｜ заминка ｜ Бурито & Ёлкa [EwWwwyTXSJc]_seg0001"
    _write_manifest_for_segment(output_root, segment_id)
    _write_assets_for_segment(output_root, segment_id)
    client = create_review_app(output_root).test_client()

    response = client.get(
        "/api/segments/"
        "%D0%B7%D0%B0%D0%BD%D1%8F%D1%82%D0%B8%D1%8F%20%D0%BE%D1%82%20MaDDance%20Studio%20%EF%BD%9C%20"
        "%D0%B7%D0%B0%D0%BC%D0%B8%D0%BD%D0%BA%D0%B0%20%EF%BD%9C%20%D0%91%D1%83%D1%80%D0%B8%D1%82%D0%BE"
        "%20%26%20%D0%81%D0%BB%D0%BAa%20%5BEwWwwyTXSJc%5D_seg0001"
    )

    assert response.status_code == 200
    assert response.json()["record"]["segment_id"] == segment_id


def test_root_serves_review_app_shell(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/")

    assert response.status_code == 200
    assert "Segment Viewer" in response.text
    assert "Segment Timeline" in response.text
    assert "Shared segment clock" in response.text
    assert "Playback Rate" in response.text
    assert "Baseline Eval" in response.text
    assert "Use Context Audio" in response.text
    assert "Jump to Video" in response.text
    assert 'id="segment-mode-button"' in response.text
    assert 'id="eval-mode-button"' in response.text
    assert 'id="eval-split-select"' in response.text
    assert 'id="playback-status-label"' in response.text
    assert 'id="play-pause-button"' in response.text
    assert 'id="timeline-slider"' in response.text
    assert 'id="playback-rate-select"' in response.text
    assert 'id="video-search-input"' in response.text
    assert 'id="video-jump-select"' in response.text
    assert 'id="step-backward-button"' in response.text
    assert 'id="step-forward-button"' in response.text
    assert 'id="context-audio-toggle"' in response.text
    assert 'id="view-mode-toggle"' in response.text
    assert 'id="view-mode-label"' in response.text
    assert 'id="pose-source-select"' in response.text
    assert 'id="current-time-label"' in response.text
    assert 'id="duration-label"' in response.text
    assert 'id="audio-player"' in response.text
    assert 'id="prev-button"' in response.text
    assert 'id="next-button"' in response.text
    assert 'id="random-button"' in response.text
    assert "Save review" not in response.text
    assert "Apply" not in response.text
    assert 'id="filters-form"' not in response.text
    assert 'id="review-form"' not in response.text
    assert 'data-status="approved"' not in response.text


def _write_manifest_with_trajectory(output_root: Path) -> None:
    """Write a manifest record that includes a trajectory_path."""
    traj_path = output_root / "trajectories" / "seg1.json"
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj = AbsoluteTrajectory(
        timestamps=[0.0, 0.033, 0.066, 0.1],
        hip_midpoints_xyz=[[i * 0.01, 0.0, 0.0] for i in range(4)],
    )
    traj_path.write_bytes(traj.model_dump_json_bytes())

    manifest_path = output_root / "dataset" / "metadata.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        '{"segment_id":"seg1","video_id":"vid1","time_start":0.0,"time_end":1.0,"bpm":120.0,'
        '"beat_timestamps":[0.0],"mel_path":"output/features/audio/seg1.npy",'
        '"pose_raw_path":"output/poses/raw/seg1.npy","pose_norm_path":"output/poses/normalized/seg1.npy",'
        f'"trajectory_path":"{traj_path}","cluster_id":2,"split":"train"}}\n',
        encoding="utf-8",
    )


def test_segment_detail_includes_trajectory_when_available(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest_with_trajectory(output_root)
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/segments/seg1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["assets"]["world_travel_available"] is True
    assert payload["assets"]["trajectory"]["available"] is True
    assert payload["assets"]["trajectory"]["n_frames"] == 4
    assert payload["assets"]["trajectory"]["error"] is None
    assert len(payload["assets"]["trajectory"]["timestamps"]) == 4
    assert len(payload["assets"]["trajectory"]["hip_midpoints_xyz"]) == 4


def test_segment_detail_world_travel_unavailable_when_no_trajectory(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/segments/seg1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["assets"]["world_travel_available"] is False
    assert payload["assets"]["trajectory"]["available"] is False
    assert payload["assets"]["trajectory"]["error"] is not None


def test_segment_detail_world_travel_unavailable_when_trajectory_file_missing(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    # Manifest with a trajectory_path pointing to a non-existent file
    manifest_path = output_root / "dataset" / "metadata.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        '{"segment_id":"seg1","video_id":"vid1","time_start":0.0,"time_end":1.0,"bpm":120.0,'
        '"beat_timestamps":[0.0],"mel_path":"output/features/audio/seg1.npy",'
        '"pose_raw_path":"output/poses/raw/seg1.npy","pose_norm_path":"output/poses/normalized/seg1.npy",'
        '"trajectory_path":"output/trajectories/seg1.json","cluster_id":null,"split":null}\n',
        encoding="utf-8",
    )
    _write_assets(output_root)
    client = create_review_app(output_root).test_client()

    response = client.get("/api/segments/seg1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["assets"]["world_travel_available"] is False
    assert payload["assets"]["trajectory"]["available"] is False
    assert payload["assets"]["trajectory"]["error"] is not None


def _write_video_manifest(output_root: Path, entries: list[dict]) -> None:
    import json as _json

    path = output_root / "artifacts" / "01_video_manifest.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(_json.dumps(e) for e in entries) + "\n"
    path.write_text(lines, encoding="utf-8")


def _base_video_entry(video_id: str, channel: str | None) -> dict:
    return {
        "id": video_id,
        "path": f"/videos/{video_id}.mp4",
        "duration": 30.0,
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "codec": "h264",
        "has_audio": True,
        "channel": channel,
    }


def test_api_channels_returns_sorted_non_none_channels(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_video_manifest(output_root, [
        _base_video_entry("vid1", "antonperekin"),
        _base_video_entry("vid2", "zarinfard"),
        _base_video_entry("vid3", None),
    ])
    client = create_review_app(output_root).test_client()

    response = client.get("/api/channels")

    assert response.status_code == 200
    payload = response.json()
    assert payload["channels"] == ["antonperekin", "zarinfard"]


def test_api_channels_returns_empty_when_all_none(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_video_manifest(output_root, [
        _base_video_entry("vid1", None),
        _base_video_entry("vid2", None),
    ])
    client = create_review_app(output_root).test_client()

    response = client.get("/api/channels")

    assert response.status_code == 200
    assert response.json()["channels"] == []


def test_eval_samples_endpoint_returns_ranked_samples(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    _write_eval_artifacts(output_root, split="val")
    client = create_review_app(output_root).test_client()

    response = client.get("/api/eval-samples?split=val")

    assert response.status_code == 200
    payload = response.json()
    assert payload["inspection_mode"] == "baseline_eval"
    assert payload["split"] == "val"
    assert payload["total"] == 1
    assert payload["items"][0]["sample"]["sample_id"] == "sample0"
    assert payload["items"][0]["metrics"]["mae"] == 0.1


def test_eval_sample_detail_returns_prediction_and_target_pose(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_manifest(output_root)
    _write_assets(output_root)
    _write_eval_artifacts(output_root, split="val")
    client = create_review_app(output_root).test_client()

    response = client.get("/api/eval-samples/sample0?split=val")

    assert response.status_code == 200
    payload = response.json()
    assert payload["inspection"]["mode"] == "baseline_eval"
    assert payload["sample"]["sample_id"] == "sample0"
    assert payload["metrics"]["mae"] == 0.1
    assert payload["assets"]["pose"]["frames"][0][0][0] == 2.0
    assert payload["assets"]["target_pose"]["frames"][0][0][0] == 1.0
    assert payload["audio"]["duration"] == 1.0


def _write_two_channel_manifest(output_root: Path) -> None:
    manifest_path = output_root / "dataset" / "metadata.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        '{"segment_id":"seg1","video_id":"vid1","time_start":0.0,"time_end":1.0,"bpm":120.0,'
        '"beat_timestamps":[0.0],"mel_path":"output/features/audio/seg1.npy",'
        '"pose_raw_path":"output/poses/raw/seg1.npy","pose_norm_path":"output/poses/normalized/seg1.npy",'
        '"cluster_id":null,"split":null}\n'
        '{"segment_id":"seg2","video_id":"vid2","time_start":0.0,"time_end":1.0,"bpm":120.0,'
        '"beat_timestamps":[0.0],"mel_path":"output/features/audio/seg2.npy",'
        '"pose_raw_path":"output/poses/raw/seg2.npy","pose_norm_path":"output/poses/normalized/seg2.npy",'
        '"cluster_id":null,"split":null}\n',
        encoding="utf-8",
    )


def test_channel_query_param_filters_segments_end_to_end(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    _write_two_channel_manifest(output_root)
    _write_video_manifest(output_root, [
        _base_video_entry("vid1", "antonperekin"),
        _base_video_entry("vid2", "zarinfard"),
    ])
    client = create_review_app(output_root).test_client()

    response = client.get("/api/segments?channel=antonperekin")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 1
    assert payload["items"][0]["record"]["segment_id"] == "seg1"
    assert payload["video_channels"]["vid1"] == "antonperekin"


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
