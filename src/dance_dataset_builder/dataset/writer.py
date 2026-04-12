"""JSONL writer for DatasetRecord collections."""

from __future__ import annotations

from pathlib import Path

from dance_dataset_builder.domain.models import DatasetRecord


def write_jsonl(records: list[DatasetRecord], path: Path) -> None:
    """Write a list of DatasetRecords to a newline-delimited JSON file.

    Uses orjson (via ``model_dump_json_bytes``) for fast serialisation.
    Creates parent directories automatically.

    Parameters
    ----------
    records:
        DatasetRecord instances to serialise.
    path:
        Destination file path.  Created (or overwritten) by this call.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        for record in records:
            fh.write(record.model_dump_json_bytes())
            fh.write(b"\n")
