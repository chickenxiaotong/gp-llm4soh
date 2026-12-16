"""Temporal patch extraction and input-level fusion."""

import math
import torch
import torch.nn as nn


def patch_count(L, P=4, S=2):
    """Number of temporal patches for a given lookback."""
    return 1 + math.ceil(max(L - P, 0) / S)


def right_padding(L, P=4, S=2):
    """Number of replicated values needed at the right boundary."""
    K = patch_count(L, P, S)
    return P + (K - 1) * S - L


def replicate_last_value(x, R):
    """Replicate the last observed value R times along the time axis."""
    if R == 0:
        return x
    last = x[:, -1:, :].repeat(1, R, 1)
    return torch.cat([x, last], dim=1)


def temporal_patches(x, P=4, S=2):
    """Slice each variable along the time axis into patches.

    Args:
        x: Tensor of shape [B, L, N].
        P: Patch length.
        S: Patch stride.
    Returns:
        Tensor of shape [B, N, K, P].
    """
    L = x.size(1)
    R = right_padding(L, P, S)
    x_pad = replicate_last_value(x, R)
    x_t = x_pad.transpose(1, 2)
    return x_t.unfold(dimension=2, size=P, step=S)


class PatchEmbedding(nn.Module):
    """Project patches into the adapter dimension with positional encoding.

    The positional encoding is indexed by patch position k in [0, K - 1].
    The maximum patch count 64 is an illustrative configuration.
    """

    def __init__(self, d_model=128, max_patches=64):
        super().__init__()
        self.proj = nn.Linear(4, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 1, max_patches, d_model))

    def forward(self, patches):
        K = patches.size(2)
        pos = self.pos_embed[:, :, :K, :]
        return self.proj(patches) + pos


class InputFusion(nn.Module):
    """Fuse graph embeddings with temporal patch embeddings."""

    def __init__(self, d_model=128):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(d_model))

    def forward(self, E_graph_expanded, E_patch):
        return self.alpha * E_graph_expanded + E_patch
