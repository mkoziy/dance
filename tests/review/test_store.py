from __future__ import annotations

from pathlib import Path

from dance_dataset_builder.review.store import ReviewStore


def test_load_annotations_returns_empty_when_file_missing(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path / "review_annotations.jsonl")

    assert store.load() == {}


def test_upsert_persists_annotations_sorted_by_segment_id(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path / "review_annotations.jsonl")

    store.upsert("seg2", status="rejected", note="off beat")
    store.upsert("seg1", status="approved", note="")

    reloaded = store.load()

    assert list(reloaded) == ["seg1", "seg2"]
    assert reloaded["seg2"].status == "rejected"
    assert reloaded["seg2"].note == "off beat"


def test_load_ignores_unknown_jsonl_lines_without_segment_id(tmp_path: Path) -> None:
    path = tmp_path / "review_annotations.jsonl"
    path.write_text('{"status":"approved"}\n{"segment_id":"seg1","status":"approved"}\n')

    store = ReviewStore(path)
    loaded = store.load()

    assert list(loaded) == ["seg1"]

