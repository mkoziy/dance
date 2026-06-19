"""Local HTTP review app for browsing and annotating dataset segments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import orjson

from dance_dataset_builder.domain.models import DatasetRecord, TrainingSample, VideoMetadata
from dance_dataset_builder.review.assets import (
    load_mel_asset_path,
    load_pose_asset_path,
    load_segment_assets,
)
from dance_dataset_builder.review.audio_clip import build_audio_clip
from dance_dataset_builder.review.manifest import load_manifest
from dance_dataset_builder.review.models import SegmentAssets
from dance_dataset_builder.review.query import filter_records
from dance_dataset_builder.training.data import load_training_sample_metadata


@dataclass
class Response:
    status_code: int
    body: bytes
    headers: dict[str, str]

    @property
    def text(self) -> str:
        return self.body.decode("utf-8")

    def json(self) -> Any:
        return orjson.loads(self.body)


class TestClient:
    def __init__(self, app: ReviewApp) -> None:
        self.app = app

    def get(self, path: str, *, headers: dict[str, str] | None = None) -> Response:
        return self.app.handle("GET", path, headers=headers)


class ReviewApp:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.manifest_path = output_root / "dataset" / "metadata.jsonl"
        self.static_root = Path(__file__).with_name("static")

    def test_client(self) -> TestClient:
        return TestClient(self)

    def handle(
        self,
        method: str,
        raw_path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> Response:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        request_headers = headers or {}

        try:
            if method == "GET" and path == "/":
                return self._serve_static("index.html", "text/html; charset=utf-8")
            if method == "GET" and path == "/app.css":
                return self._serve_static("app.css", "text/css; charset=utf-8")
            if method == "GET" and path == "/app.js":
                return self._serve_static("app.js", "application/javascript; charset=utf-8")
            if method == "GET" and path == "/api/channels":
                return self._json_response(self._list_channels())
            if method == "GET" and path == "/api/segments":
                return self._json_response(self._list_segments(query))
            if method == "GET" and path.startswith("/api/segments/"):
                segment_id = unquote(path.rsplit("/", 1)[-1])
                return self._json_response(self._segment_detail(segment_id))
            if method == "GET" and path == "/api/eval-samples":
                return self._json_response(self._list_eval_samples(query))
            if method == "GET" and path.startswith("/api/eval-samples/"):
                sample_id = unquote(path.rsplit("/", 1)[-1])
                return self._json_response(self._eval_sample_detail(sample_id, query))
            if method == "GET" and path.startswith("/api/audio/"):
                return self._audio_response(path, request_headers=request_headers)
        except KeyError:
            return self._json_response({"error": "segment not found"}, status=HTTPStatus.NOT_FOUND)
        except FileNotFoundError as exc:
            return self._json_response({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            return self._json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        return self._json_response({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    def _records(self) -> list[DatasetRecord]:
        return load_manifest(self.manifest_path)

    def _video_channel_map(self) -> dict[str, str | None]:
        video_manifest = self.output_root / "artifacts" / "01_video_manifest.jsonl"
        if not video_manifest.exists():
            return {}
        result: dict[str, str | None] = {}
        with video_manifest.open("rb") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    meta = VideoMetadata.model_from_json_bytes(line)
                    result[meta.id] = meta.channel
        return result

    def _list_channels(self) -> dict[str, Any]:
        vc = self._video_channel_map()
        channels = sorted({ch for ch in vc.values() if ch is not None})
        return {"channels": channels}

    def _list_segments(self, query: dict[str, list[str]]) -> dict[str, Any]:
        records = self._records()
        video_channel = self._video_channel_map()
        filtered = filter_records(
            records,
            video_channel=video_channel,
            channel=_first(query, "channel"),
            split=_first(query, "split"),
            cluster_id=_parse_optional_int(_first(query, "cluster_id")),
            video_id=_first(query, "video_id"),
            bpm_min=_parse_optional_float(_first(query, "bpm_min")),
            bpm_max=_parse_optional_float(_first(query, "bpm_max")),
        )
        video_ids = {r.video_id for r in filtered}
        video_channels = {vid: video_channel.get(vid) for vid in video_ids}
        items = [
            {"record": record.model_dump(mode="json")}
            for record in filtered
        ]
        return {"items": items, "total": len(items), "video_channels": video_channels}

    def _training_samples(self) -> list[TrainingSample]:
        return load_training_sample_metadata(self.output_root)

    def _load_eval_metrics(self, split: str) -> dict[str, Any]:
        metrics_path = self.output_root / "models" / "mobile_baseline" / "eval" / split / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Eval metrics not found: {metrics_path}")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    def _list_eval_samples(self, query: dict[str, list[str]]) -> dict[str, Any]:
        split = _first(query, "split") or "val"
        metrics = self._load_eval_metrics(split)
        metrics_by_id = {item["sample_id"]: item for item in metrics.get("samples", [])}
        records_by_id = {record.segment_id: record for record in self._records()}
        samples = [
            sample
            for sample in self._training_samples()
            if sample.split == split and sample.sample_id in metrics_by_id
        ]
        samples.sort(key=lambda sample: metrics_by_id[sample.sample_id]["mae"], reverse=True)
        video_ids = {records_by_id[sample.segment_id].video_id for sample in samples if sample.segment_id in records_by_id}
        video_channels = {vid: self._video_channel_map().get(vid) for vid in video_ids}
        items = [
            {
                "sample": sample.model_dump(mode="json"),
                "record": records_by_id[sample.segment_id].model_dump(mode="json"),
                "metrics": metrics_by_id[sample.sample_id],
            }
            for sample in samples
            if sample.segment_id in records_by_id
        ]
        return {
            "items": items,
            "total": len(items),
            "video_channels": video_channels,
            "inspection_mode": "baseline_eval",
            "split": split,
        }

    def _segment_detail(self, segment_id: str) -> dict[str, Any]:
        records = self._records()
        records_by_id = {record.segment_id: record for record in records}
        record = records_by_id[segment_id]
        assets = load_segment_assets(record, output_root=self.output_root)
        clip = build_audio_clip(record, output_root=self.output_root)
        return {
            "record": record.model_dump(mode="json"),
            "assets": assets.model_dump(mode="json"),
            "audio": {
                "url": f"/api/audio/{segment_id}",
                "clip_url": f"/api/audio/{segment_id}/clip",
                "context_url": f"/api/audio/{segment_id}/context",
                "duration": clip.duration,
                "time_start": clip.time_start,
                "time_end": clip.time_end,
            },
            "inspection": {"mode": "segments"},
        }

    def _eval_sample_detail(self, sample_id: str, query: dict[str, list[str]]) -> dict[str, Any]:
        split = _first(query, "split") or "val"
        metrics = self._load_eval_metrics(split)
        metrics_by_id = {item["sample_id"]: item for item in metrics.get("samples", [])}
        samples_by_id = {sample.sample_id: sample for sample in self._training_samples()}
        records_by_id = {record.segment_id: record for record in self._records()}

        sample = samples_by_id[sample_id]
        metric = metrics_by_id[sample_id]
        record = records_by_id[sample.segment_id]
        target_duration = max(sample.target_end_time - sample.target_start_time, 0.0)
        context_duration = max(sample.audio_end_time - sample.audio_start_time, 0.0)
        assets = SegmentAssets(
            mel=load_mel_asset_path(sample.audio_context_path, self.output_root, segment_duration=context_duration),
            pose=load_pose_asset_path(metric["prediction_path"], self.output_root, segment_duration=target_duration),
            target_pose=load_pose_asset_path(sample.pose_target_path, self.output_root, segment_duration=target_duration),
            world_travel_available=False,
        )
        return {
            "record": record.model_dump(mode="json"),
            "sample": sample.model_dump(mode="json"),
            "metrics": {
                "mae": metric["mae"],
                "velocity_mae": metric["velocity_mae"],
            },
            "assets": assets.model_dump(mode="json"),
            "audio": {
                "url": "",
                "clip_url": "",
                "context_url": "",
                "duration": target_duration,
                "time_start": sample.target_start_time,
                "time_end": sample.target_end_time,
            },
            "inspection": {"mode": "baseline_eval", "split": split},
        }

    def _audio_response(self, path: str, *, request_headers: dict[str, str]) -> Response:
        audio_kind = "clip"
        segment_id = path.removeprefix("/api/audio/")
        if segment_id.endswith("/clip"):
            segment_id = segment_id[: -len("/clip")]
        elif segment_id.endswith("/context"):
            segment_id = segment_id[: -len("/context")]
            audio_kind = "context"
        segment_id = unquote(segment_id)
        records_by_id = {record.segment_id: record for record in self._records()}
        clip = build_audio_clip(records_by_id[segment_id], output_root=self.output_root)
        audio_path = clip.context_path if audio_kind == "context" else clip.path
        body = audio_path.read_bytes()
        body_length = len(body)
        range_header = request_headers.get("Range")
        response_headers = {
            "Content-Type": "audio/wav",
            "Accept-Ranges": "bytes",
        }

        if range_header:
            start, end = _parse_byte_range(range_header, body_length)
            chunk = body[start : end + 1]
            response_headers["Content-Range"] = f"bytes {start}-{end}/{body_length}"
            response_headers["Content-Length"] = str(len(chunk))
            return Response(
                status_code=HTTPStatus.PARTIAL_CONTENT,
                body=chunk,
                headers=response_headers,
            )

        response_headers["Content-Length"] = str(body_length)
        return Response(
            status_code=HTTPStatus.OK,
            body=body,
            headers=response_headers,
        )

    def _serve_static(self, filename: str, content_type: str) -> Response:
        path = self.static_root / filename
        return Response(
            status_code=HTTPStatus.OK,
            body=path.read_bytes(),
            headers={"Content-Type": content_type},
        )

    def _json_response(
        self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK
    ) -> Response:
        return Response(
            status_code=int(status),
            body=orjson.dumps(payload),
            headers={"Content-Type": "application/json"},
        )


def create_review_app(output_root: Path) -> ReviewApp:
    return ReviewApp(output_root)


def serve_review_app(output_root: Path, *, host: str = "127.0.0.1", port: int = 8000) -> None:
    app = create_review_app(output_root)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._dispatch()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A003
            return

        def _dispatch(self) -> None:
            response = app.handle(self.command, self.path)
            _write_handler_response(self, response)

    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"Segment review app serving at http://{host}:{port}")
        server.serve_forever()


def _first(query: dict[str, list[str]], key: str) -> str | None:
    values = query.get(key)
    if not values:
        return None
    return values[0]


def _write_handler_response(handler: BaseHTTPRequestHandler, response: Response) -> None:
    handler.send_response(response.status_code)
    for key, value in response.headers.items():
        handler.send_header(key, value)
    handler.end_headers()
    try:
        handler.wfile.write(response.body)
    except (BrokenPipeError, ConnectionResetError):
        return


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _parse_byte_range(value: str, total_size: int) -> tuple[int, int]:
    if total_size <= 0:
        raise ValueError("Audio file is empty")
    if not value.startswith("bytes="):
        raise ValueError(f"Unsupported Range header: {value}")

    range_spec = value.removeprefix("bytes=").strip()
    if "," in range_spec:
        raise ValueError(f"Multiple byte ranges are not supported: {value}")

    start_text, _, end_text = range_spec.partition("-")
    if not _:
        raise ValueError(f"Invalid Range header: {value}")

    if start_text == "":
        suffix_length = int(end_text)
        if suffix_length <= 0:
            raise ValueError(f"Invalid Range header: {value}")
        start = max(total_size - suffix_length, 0)
        end = total_size - 1
    else:
        start = int(start_text)
        end = total_size - 1 if end_text == "" else int(end_text)

    if start < 0 or end < start or start >= total_size:
        raise ValueError(f"Range out of bounds for {total_size} bytes: {value}")

    return start, min(end, total_size - 1)
