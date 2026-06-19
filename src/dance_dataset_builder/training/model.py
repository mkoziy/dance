"""First mobile-oriented audio-to-pose baseline model."""

from __future__ import annotations

from typing import Any

from dance_dataset_builder.config.schema import MobileBaselineConfig


def build_mobile_baseline_model(
    model_config: MobileBaselineConfig,
    *,
    mel_bins: int,
    target_frames: int,
    pose_joints: int,
    pose_dims: int,
    pose_history_frames: int = 0,
) -> Any:
    """Construct the baseline model.

    Torch is imported lazily so non-training commands do not depend on the
    training extra being installed.
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - exercised in runtime environments
        raise ImportError(
            "PyTorch is required for training. Install the training extra, e.g. "
            "`uv sync --extra train --extra dev`."
        ) from exc

    history_latent_dim = model_config.latent_dim // 2 if model_config.use_pose_history else 0

    class MobileAudioToPoseModel(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.use_pose_history = model_config.use_pose_history
            self.target_frames = target_frames
            self.pose_joints = pose_joints
            self.pose_dims = pose_dims

            self.audio_encoder = nn.Sequential(
                nn.Conv1d(mel_bins, model_config.conv_channels, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(
                    model_config.conv_channels,
                    model_config.conv_channels,
                    kernel_size=5,
                    padding=2,
                    stride=2,
                ),
                nn.GELU(),
                nn.Conv1d(
                    model_config.conv_channels,
                    model_config.latent_dim,
                    kernel_size=3,
                    padding=1,
                ),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
            )

            if self.use_pose_history:
                self.pose_history_encoder = nn.GRU(
                    input_size=pose_joints * pose_dims,
                    hidden_size=history_latent_dim,
                    batch_first=True,
                )

            context_dim = model_config.latent_dim + history_latent_dim
            self.context_proj = nn.Sequential(
                nn.Linear(context_dim, model_config.decoder_hidden_dim),
                nn.GELU(),
                nn.Dropout(model_config.dropout),
            )
            self.frame_queries = nn.Parameter(
                torch.randn(target_frames, model_config.decoder_hidden_dim) * 0.02
            )
            self.decoder = nn.GRU(
                input_size=model_config.decoder_hidden_dim,
                hidden_size=model_config.decoder_hidden_dim,
                batch_first=True,
            )
            self.output_proj = nn.Linear(
                model_config.decoder_hidden_dim,
                pose_joints * pose_dims,
            )

        def forward(
            self,
            audio_context: Any,
            pose_history: Any | None = None,
            *,
            return_deltas: bool = False,
        ) -> Any:
            audio_features = self.audio_encoder(audio_context.transpose(1, 2)).squeeze(-1)
            context_parts = [audio_features]
            last_pose = None

            if self.use_pose_history:
                if pose_history is None:
                    raise ValueError("pose_history is required when use_pose_history=True")
                flattened_history = pose_history.reshape(pose_history.shape[0], pose_history.shape[1], -1)
                _, hidden = self.pose_history_encoder(flattened_history)
                context_parts.append(hidden[-1])
                last_pose = pose_history[:, -1]

            context = torch.cat(context_parts, dim=-1) if len(context_parts) > 1 else context_parts[0]
            context = self.context_proj(context)
            decoder_input = context.unsqueeze(1) + self.frame_queries.unsqueeze(0)
            decoded, _ = self.decoder(decoder_input)
            step_deltas = self.output_proj(decoded).reshape(
                -1, self.target_frames, self.pose_joints, self.pose_dims
            )
            if last_pose is None:
                predictions = step_deltas
            else:
                predictions = last_pose.unsqueeze(1) + torch.cumsum(step_deltas, dim=1)
            if return_deltas:
                return predictions, step_deltas
            return predictions

    return MobileAudioToPoseModel()
