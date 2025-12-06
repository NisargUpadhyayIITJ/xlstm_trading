from stable_baselines3.common.policies import ActorCriticPolicy
import torch
import torch.nn as nn
from xlstm import (
    xLSTMBlockStack,
    xLSTMBlockStackConfig,
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    sLSTMBlockConfig,
    sLSTMLayerConfig,
    FeedForwardConfig,
)

XLSTM_BACKEND = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"

cfg = xLSTMBlockStackConfig(
    mlstm_block=mLSTMBlockConfig(
        mlstm=mLSTMLayerConfig(
            conv1d_kernel_size=4, qkv_proj_blocksize=4, num_heads=4
        )
    ),
    slstm_block=sLSTMBlockConfig(
        slstm=sLSTMLayerConfig(
            backend='cuda',
            num_heads=4,
            conv1d_kernel_size=4,
            bias_init="powerlaw_blockdependent",
        ),
        feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu"),
    ),
    context_length=256,
    num_blocks=7,
    embedding_dim=128,
    slstm_at=[1],

)


class SharedXLSTMExtractor(nn.Module):
    """
    Custom MLP extractor that feeds flattened observations through a small MLP
    followed by the xLSTM stack. The same latent is used for both actor and critic.
    """

    def __init__(self, input_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.pre_mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_size),
            nn.ReLU(),
        )
        self.lstm = xLSTMBlockStack(cfg)
        self.latent_dim_pi = hidden_size
        self.latent_dim_vf = hidden_size

    def _call_lstm(self, features: torch.Tensor) -> torch.Tensor:
        # Ensure sequence dimension for XLSTM
        if features.dim() == 1:
            features = features.unsqueeze(0).unsqueeze(0)
        elif features.dim() == 2:
            features = features.unsqueeze(1)

        out = self.lstm(features)
        if isinstance(out, tuple):
            lstm_out = out[0]
        else:
            lstm_out = out

        if lstm_out.dim() == 3:
            return lstm_out[:, -1, :]
        if lstm_out.dim() == 2:
            return lstm_out
        return lstm_out.reshape(lstm_out.shape[0], -1)

    def _compute_latent(self, features: torch.Tensor) -> torch.Tensor:
        shared = self.pre_mlp(features)
        return self._call_lstm(shared)

    def forward(self, features: torch.Tensor):
        latent = self._compute_latent(features)
        return latent, latent

    def forward_actor(self, features: torch.Tensor):
        return self._compute_latent(features)

    def forward_critic(self, features: torch.Tensor):
        return self._compute_latent(features)


class xLSTMPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        self.hidden_size = 128
        super().__init__(*args, **kwargs, net_arch=[])

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = SharedXLSTMExtractor(self.features_dim, self.hidden_size)
