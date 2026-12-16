"""Temporal aggregation and residual estimation heads."""

import torch
import torch.nn as nn


class TemporalAggregator(nn.Module):
    """Compress temporal hidden states into a degradation correction.

    The input is flattened over the temporal dimension. For an input
    [B, T, d_model] the flattened width is T * d_model. The intermediate
    widths 256 and 64 are illustrative configurations.
    """

    def __init__(self, seq_len, d_model=128, hidden=256):
        super().__init__()
        self.flat_dim = seq_len * d_model
        self.compression = nn.Sequential(
            nn.Linear(self.flat_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 64),
            nn.ReLU(),
        )
        self.proj = nn.Linear(64, 1)

    def forward(self, H):
        x = H.flatten(1)
        x = self.compression(x)
        return self.proj(x).squeeze(-1)


class ResidualHead(nn.Module):
    """Capture the local observable health state from the latest frame.

    The hidden width 64 is an illustrative configuration.
    """

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_last):
        return self.mlp(x_last).squeeze(-1)
