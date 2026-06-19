"""Training loop for the first mobile baseline model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger
from tqdm import tqdm

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.training.data import (
    TrainingDatasetItem,
    TrainingSampleDataset,
    load_training_sample_spec,
)
from dance_dataset_builder.training.model import build_mobile_baseline_model


def _require_torch() -> Any:
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:  # pragma: no cover - exercised in runtime environments
        raise ImportError(
            "PyTorch is required for training. Install the training extra, e.g. "
            "`uv sync --extra train --extra dev`."
        ) from exc
    return torch, functional


def _collate_batch(batch: list[TrainingDatasetItem], torch: Any) -> dict[str, Any]:
    audio_context = torch.stack(
        [torch.from_numpy(item["audio_context"]).float() for item in batch]
    )
    pose_target = torch.stack(
        [torch.from_numpy(item["pose_target"]).float() for item in batch]
    )
    pose_history = None
    if batch[0]["pose_history"] is not None:
        pose_history = torch.stack(
            [torch.from_numpy(item["pose_history"]).float() for item in batch]
        )
    return {
        "audio_context": audio_context,
        "pose_history": pose_history,
        "pose_target": pose_target,
    }


def _compute_training_losses(
    predictions: Any,
    predicted_deltas: Any,
    pose_target: Any,
    pose_history: Any | None,
    *,
    smoothness_weight: float,
    delta_loss_weight: float,
    functional: Any,
) -> tuple[Any, dict[str, Any]]:
    """Compute the training objective components for one batch.

    Pose reconstruction stays on Smooth L1 for robustness, while motion terms
    use plain L1 so under-powered deltas are penalized proportionally instead
    of falling into the near-zero quadratic region too easily.
    """
    import torch

    pose_loss = functional.smooth_l1_loss(predictions, pose_target)
    target_deltas = pose_target[:, 1:] - pose_target[:, :-1]
    predicted_velocity = predictions[:, 1:] - predictions[:, :-1]
    velocity_loss = functional.l1_loss(predicted_velocity, target_deltas)
    if pose_history is None:
        delta_targets = pose_target
    else:
        delta_targets = torch.cat(
            [
                pose_target[:, :1] - pose_history[:, -1:].to(pose_target.dtype),
                target_deltas,
            ],
            dim=1,
        )
    delta_loss = functional.l1_loss(predicted_deltas, delta_targets)
    loss = pose_loss + (smoothness_weight * velocity_loss) + (delta_loss_weight * delta_loss)
    return loss, {
        "pose_loss": pose_loss,
        "velocity_loss": velocity_loss,
        "delta_loss": delta_loss,
    }


def _run_epoch(
    model: Any,
    loader: Any,
    *,
    optimizer: Any | None,
    device: Any,
    smoothness_weight: float,
    delta_loss_weight: float,
    torch: Any,
    functional: Any,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(mode=is_training)

    total_loss = 0.0
    total_pose_loss = 0.0
    total_velocity_loss = 0.0
    total_delta_loss = 0.0
    total_items = 0

    context_manager = torch.enable_grad if is_training else torch.inference_mode

    for batch in loader:
        with context_manager():
            audio_context = batch["audio_context"].to(device)
            pose_target = batch["pose_target"].to(device)
            pose_history = batch["pose_history"]
            if pose_history is not None:
                pose_history = pose_history.to(device)

            if is_training:
                assert optimizer is not None
                optimizer.zero_grad()

            predictions, predicted_deltas = model(
                audio_context,
                pose_history,
                return_deltas=True,
            )
            loss, loss_terms = _compute_training_losses(
                predictions,
                predicted_deltas,
                pose_target,
                pose_history,
                smoothness_weight=smoothness_weight,
                delta_loss_weight=delta_loss_weight,
                functional=functional,
            )
            pose_loss = loss_terms["pose_loss"]
            velocity_loss = loss_terms["velocity_loss"]
            delta_loss = loss_terms["delta_loss"]

            if is_training:
                assert optimizer is not None
                loss.backward()
                optimizer.step()

        batch_size = int(audio_context.shape[0])
        total_items += batch_size
        total_loss += float(loss.item()) * batch_size
        total_pose_loss += float(pose_loss.item()) * batch_size
        total_velocity_loss += float(velocity_loss.item()) * batch_size
        total_delta_loss += float(delta_loss.item()) * batch_size

    if total_items == 0:
        return {"loss": 0.0, "pose_loss": 0.0, "velocity_loss": 0.0, "delta_loss": 0.0}

    return {
        "loss": total_loss / total_items,
        "pose_loss": total_pose_loss / total_items,
        "velocity_loss": total_velocity_loss / total_items,
        "delta_loss": total_delta_loss / total_items,
    }


def train_mobile_baseline(output_root: Path, config: PipelineConfig) -> dict[str, Any]:
    """Train the first mobile-oriented audio-to-pose baseline."""
    torch, functional = _require_torch()
    training_cfg = config.downstream.training
    model_cfg = config.downstream.mobile_baseline
    sample_spec = load_training_sample_spec(output_root)

    train_dataset = TrainingSampleDataset.from_output_root(output_root, split="train")
    val_dataset = TrainingSampleDataset.from_output_root(output_root, split="val")
    if len(train_dataset) == 0:
        raise ValueError("No training samples found under output/training for split='train'")

    first_sample = train_dataset[0]
    audio_shape = first_sample["audio_context"].shape
    pose_shape = first_sample["pose_target"].shape
    pose_history = first_sample["pose_history"]

    if model_cfg.use_pose_history and pose_history is None:
        raise ValueError(
            "downstream.mobile_baseline.use_pose_history=True but training samples have no pose history"
        )

    model = build_mobile_baseline_model(
        model_cfg,
        mel_bins=int(audio_shape[1]),
        target_frames=int(pose_shape[0]),
        pose_joints=int(pose_shape[1]),
        pose_dims=int(pose_shape[2]),
        pose_history_frames=(int(pose_history.shape[0]) if pose_history is not None else 0),
    )
    device = torch.device(training_cfg.device)
    model.to(device)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=min(training_cfg.batch_size, len(train_dataset)),
        shuffle=True,
        collate_fn=lambda batch: _collate_batch(batch, torch),
    )
    val_loader = (
        torch.utils.data.DataLoader(
            val_dataset,
            batch_size=min(training_cfg.batch_size, len(val_dataset)),
            shuffle=False,
            collate_fn=lambda batch: _collate_batch(batch, torch),
        )
        if len(val_dataset) > 0
        else None
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_cfg.learning_rate,
        weight_decay=training_cfg.weight_decay,
    )

    output_dir = output_root / training_cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    best_checkpoint = output_dir / "best_model.pt"

    for epoch in tqdm(range(training_cfg.epochs), desc="Training baseline", unit="epoch"):
        train_metrics = _run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            device=device,
            smoothness_weight=training_cfg.smoothness_weight,
            delta_loss_weight=training_cfg.delta_loss_weight,
            torch=torch,
            functional=functional,
        )
        val_metrics = (
            _run_epoch(
                model,
                val_loader,
                optimizer=None,
                device=device,
                smoothness_weight=training_cfg.smoothness_weight,
                delta_loss_weight=training_cfg.delta_loss_weight,
                torch=torch,
                functional=functional,
            )
            if val_loader is not None
            else None
        )

        epoch_result: dict[str, Any] = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(epoch_result)
        logger.info("epoch {} train_loss={:.4f}", epoch + 1, train_metrics["loss"])

        score = val_metrics["loss"] if val_metrics is not None else train_metrics["loss"]
        if score < best_val_loss:
            best_val_loss = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "sample_spec": sample_spec.model_dump(),
                    "model_config": model_cfg.model_dump(),
                    "audio_shape": list(audio_shape),
                    "pose_shape": list(pose_shape),
                },
                best_checkpoint,
            )

    metrics = {
        "model_name": model_cfg.model_name,
        "sample_spec": sample_spec.model_dump(),
        "model_config": model_cfg.model_dump(),
        "training_config": training_cfg.model_dump(),
        "history": history,
        "best_checkpoint": str(best_checkpoint),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
