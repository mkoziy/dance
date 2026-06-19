"""Utilities for reading materialized training samples."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
import orjson

from dance_dataset_builder.domain.models import TrainingSample, TrainingSampleSpec


class TrainingDatasetItem(TypedDict):
    sample_id: str
    audio_context: np.ndarray
    pose_history: np.ndarray | None
    pose_target: np.ndarray


def load_training_sample_spec(output_root: Path) -> TrainingSampleSpec:
    path = output_root / "training" / "spec.json"
    if not path.exists():
        raise FileNotFoundError(f"Training sample spec not found: {path}")
    return TrainingSampleSpec.model_from_json_bytes(path.read_bytes())


def load_training_sample_metadata(output_root: Path) -> list[TrainingSample]:
    path = output_root / "training" / "metadata.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Training metadata not found: {path}")

    samples: list[TrainingSample] = []
    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                samples.append(TrainingSample.model_validate(orjson.loads(line)))
    return samples


class TrainingSampleDataset:
    """Numpy-backed view over materialized training samples."""

    def __init__(self, samples: list[TrainingSample]) -> None:
        self.samples = samples

    @classmethod
    def from_output_root(
        cls,
        output_root: Path,
        *,
        split: str | None = None,
    ) -> TrainingSampleDataset:
        samples = load_training_sample_metadata(output_root)
        if split is not None:
            samples = [sample for sample in samples if sample.split == split]
        return cls(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> TrainingDatasetItem:
        sample = self.samples[index]
        pose_history = (
            np.load(sample.pose_history_path)
            if sample.pose_history_path is not None
            else None
        )
        return {
            "sample_id": sample.sample_id,
            "audio_context": np.load(sample.audio_context_path).astype(np.float32, copy=False),
            "pose_history": (
                pose_history.astype(np.float32, copy=False)
                if pose_history is not None
                else None
            ),
            "pose_target": np.load(sample.pose_target_path).astype(np.float32, copy=False),
        }
