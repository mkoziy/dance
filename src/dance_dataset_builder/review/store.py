"""Persistent JSONL storage for human review annotations."""

from __future__ import annotations

from pathlib import Path

import orjson

from dance_dataset_builder.review.models import ReviewAnnotation, ReviewStatus, utc_timestamp


class ReviewStore:
    """Read and write segment review annotations as deterministic JSONL."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict[str, ReviewAnnotation]:
        if not self.path.exists():
            return {}

        annotations: dict[str, ReviewAnnotation] = {}
        with self.path.open("rb") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue
                segment_id = payload.get("segment_id")
                if not isinstance(segment_id, str) or not segment_id:
                    continue
                try:
                    annotation = ReviewAnnotation.model_validate(payload)
                except Exception:
                    continue
                annotations[segment_id] = annotation

        return {segment_id: annotations[segment_id] for segment_id in sorted(annotations)}

    def upsert(self, segment_id: str, *, status: ReviewStatus, note: str) -> ReviewAnnotation:
        annotations = self.load()
        annotation = ReviewAnnotation(
            segment_id=segment_id,
            status=status,
            note=note,
            updated_at=utc_timestamp(),
        )
        annotations[segment_id] = annotation
        self._write_all(annotations)
        return annotation

    def _write_all(self, annotations: dict[str, ReviewAnnotation]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as handle:
            for segment_id in sorted(annotations):
                handle.write(annotations[segment_id].model_dump_json_bytes())
                handle.write(b"\n")
