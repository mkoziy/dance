from __future__ import annotations

import pytest


def test_motion_losses_use_l1_to_penalize_underpowered_deltas() -> None:
    torch = pytest.importorskip("torch")

    from dance_dataset_builder.training.trainer import _compute_training_losses

    predictions = torch.tensor([0.05, 0.10], dtype=torch.float32).reshape(1, 2, 1, 1)
    predicted_deltas = torch.tensor([0.05, 0.05], dtype=torch.float32).reshape(1, 2, 1, 1)
    pose_target = torch.tensor([0.20, 0.40], dtype=torch.float32).reshape(1, 2, 1, 1)
    pose_history = torch.zeros((1, 1, 1, 1), dtype=torch.float32)

    _, loss_terms = _compute_training_losses(
        predictions,
        predicted_deltas,
        pose_target,
        pose_history,
        smoothness_weight=0.1,
        delta_loss_weight=0.5,
        functional=torch.nn.functional,
    )

    assert torch.isclose(loss_terms["velocity_loss"], torch.tensor(0.15))
    assert torch.isclose(loss_terms["delta_loss"], torch.tensor(0.15))
