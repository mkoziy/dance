"""Local HTTP review app for browsing and annotating dataset segments."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import orjson

from dance_dataset_builder.domain.models import DatasetRecord, VideoMetadata
from dance_dataset_builder.review.assets import load_segment_assets
from dance_dataset_builder.review.audio_clip import build_audio_clip
from dance_dataset_builder.review.manifest import load_manifest
from dance_dataset_builder.review.query import filter_records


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
