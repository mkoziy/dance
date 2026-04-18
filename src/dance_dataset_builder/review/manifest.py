"""Manifest loading helpers for the review app."""

from __future__ import annotations

from pathlib import Path

import orjson

from dance_dataset_builder.domain.models import DatasetRecord


def load_manifest(path: Path) -> list[DatasetRecord]:
    if not path.exists():
        return []

    records: list[DatasetRecord] = []
    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            records.append(DatasetRecord.model_validate(orjson.loads(line)))
    return records

