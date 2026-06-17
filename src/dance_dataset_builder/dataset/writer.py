"""JSONL writer for serialisable model collections."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class _JsonlWritable(Protocol):
    def model_dump_json_bytes(self) -> bytes: ...


def write_jsonl(records: Sequence[_JsonlWritable], path: Path) -> None:
    """Write a list of pydantic records to a newline-delimited JSON file.

    Uses orjson (via ``model_dump_json_bytes``) for fast serialisation.
    Creates parent directories automatically.

    Parameters
    ----------
    records:
        Pydantic model instances to serialise.
    path:
        Destination file path.  Created (or overwritten) by this call.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        for record in records:
            fh.write(record.model_dump_json_bytes())
            fh.write(b"\n")
