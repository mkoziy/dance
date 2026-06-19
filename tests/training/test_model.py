from __future__ import annotations

import pytest


def test_mobile_baseline_uses_pose_history_as_residual_anchor() -> None:
    torch = pytest.importorskip("torch")

    from dance_dataset_builder.config.schema import MobileBaselineConfig
    from dance_dataset_builder.training.model import build_mobile_baseline_model

    model = build_mobile_baseline_model(
        MobileBaselineConfig(
            conv_channels=8,
            latent_dim=16,
            decoder_hidden_dim=16,
            dropout=0.0,
            use_pose_history=True,
        ),
        mel_bins=4,
        target_frames=3,
        pose_joints=2,
        pose_dims=3,
        pose_history_frames=2,
    )
    audio_context = torch.randn(2, 5, 4)
    pose_history = torch.randn(2, 2, 2, 3)

    predictions, step_deltas = model(audio_context, pose_history, return_deltas=True)

    reconstructed = pose_history[:, -1:].expand(-1, 3, -1, -1) + torch.cumsum(step_deltas, dim=1)
    assert predictions.shape == (2, 3, 2, 3)
    assert step_deltas.shape == (2, 3, 2, 3)
    assert torch.allclose(predictions, reconstructed)
