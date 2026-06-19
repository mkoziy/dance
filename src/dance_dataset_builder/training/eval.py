"""Evaluation and artifact export for the mobile baseline model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from pydantic import ValidationError
from tqdm import tqdm

from dance_dataset_builder.config.schema import MobileBaselineConfig, PipelineConfig
from dance_dataset_builder.training.data import TrainingSampleDataset
from dance_dataset_builder.training.model import build_mobile_baseline_model
from dance_dataset_builder.training.trainer import _require_torch


def evaluate_mobile_baseline(
    output_root: Path,
    config: PipelineConfig,
    *,
    split: str = "val",
    max_samples: int | None = 16,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Run checkpointed baseline inference and persist prediction artifacts."""
    torch, _ = _require_torch()
    training_cfg = config.downstream.training
    dataset = TrainingSampleDataset.from_output_root(output_root, split=split)
    if len(dataset) == 0:
        raise ValueError(f"No training samples found under output/training for split={split!r}")

    checkpoint = checkpoint_path or (output_root / training_cfg.output_dir / "best_model.pt")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {checkpoint}")

    payload = torch.load(checkpoint, map_location="cpu")
    try:
        model_config = MobileBaselineConfig.model_validate(payload["model_config"])
    except (KeyError, ValidationError) as exc:
        raise ValueError(f"Invalid baseline checkpoint metadata in {checkpoint}") from exc

    audio_shape = payload["audio_shape"]
    pose_shape = payload["pose_shape"]
    model = build_mobile_baseline_model(
        model_config,
        mel_bins=int(audio_shape[1]),
        target_frames=int(pose_shape[0]),
        pose_joints=int(pose_shape[1]),
        pose_dims=int(pose_shape[2]),
    )
    model.load_state_dict(payload["model_state_dict"])
    device = torch.device(training_cfg.device)
    model.to(device)
    model.eval()

    eval_root = output_root / training_cfg.output_dir / "eval" / split
    predictions_root = eval_root / "predictions"
    targets_root = eval_root / "targets"
    predictions_root.mkdir(parents=True, exist_ok=True)
    targets_root.mkdir(parents=True, exist_ok=True)

    count = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    results: list[dict[str, Any]] = []
    total_mae = 0.0
    total_velocity_mae = 0.0

    with torch.inference_mode():
        for index in tqdm(range(count), desc=f"Evaluating {split}", unit="sample"):
            item = dataset[index]
            audio_context = torch.from_numpy(item["audio_context"]).unsqueeze(0).to(device)
            pose_history = item["pose_history"]
            pose_history_tensor = (
                torch.from_numpy(pose_history).unsqueeze(0).to(device)
                if pose_history is not None
                else None
            )
            prediction = model(audio_context, pose_history_tensor).squeeze(0).cpu().numpy()
            target = item["pose_target"]

            mae = float(np.mean(np.abs(prediction - target)))
            velocity_mae = float(
                np.mean(np.abs((prediction[1:] - prediction[:-1]) - (target[1:] - target[:-1])))
            )
            total_mae += mae
            total_velocity_mae += velocity_mae

            sample_id = item["sample_id"]
            prediction_path = predictions_root / f"{sample_id}.npy"
            target_path = targets_root / f"{sample_id}.npy"
            np.save(prediction_path, prediction.astype(np.float32))
            np.save(target_path, target.astype(np.float32))
            results.append(
                {
                    "sample_id": sample_id,
                    "prediction_path": str(prediction_path),
                    "target_path": str(target_path),
                    "mae": mae,
                    "velocity_mae": velocity_mae,
                }
            )

    metrics = {
        "split": split,
        "checkpoint_path": str(checkpoint),
        "num_samples": count,
        "mean_mae": (total_mae / count) if count else 0.0,
        "mean_velocity_mae": (total_velocity_mae / count) if count else 0.0,
        "samples": results,
    }
    (eval_root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(
        "evaluated baseline on {} {} samples: mean_mae={:.4f} mean_velocity_mae={:.4f}",
        count,
        split,
        metrics["mean_mae"],
        metrics["mean_velocity_mae"],
    )
    return metrics
