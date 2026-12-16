"""End-to-end illustrative assembly of GP-LLM4SOH.

The adapter-space tokens and the backbone hidden space are connected
through abstract input and output alignment operations.
"""

import torch.nn as nn

from graph import build_graph, GCNStack
from patch import temporal_patches, PatchEmbedding, InputFusion, patch_count
from backbone import FrozenOPTBackbone
from head import TemporalAggregator, ResidualHead


class GP_LLM4SOH(nn.Module):
    """Graph-to-token battery state-of-health estimator."""

    def __init__(self, N, L=10, d_model=128, P=4, S=2):
        super().__init__()
        self.gcn = GCNStack(in_dim=4, hidden_dim=64, out_dim=d_model)
        self.patch_embed = PatchEmbedding(d_model)
        self.fusion = InputFusion(d_model)
        self.backbone = FrozenOPTBackbone()
        self.tokens_per_variable = patch_count(L, P, S)
        self.aggregator = TemporalAggregator(
            seq_len=N * self.tokens_per_variable, d_model=d_model
        )
        self.residual_head = ResidualHead(N)

    def forward(self, X, L):
        V, A_hat = build_graph(X, L)
        E_graph = self.gcn(V, A_hat)
        patches = temporal_patches(X)
        E_patch = self.patch_embed(patches)
        E_graph_expanded = E_graph.unsqueeze(2).expand_as(E_patch)
        E_fused = self.fusion(E_graph_expanded, E_patch)

        B, N, K, D = E_fused.shape
        tokens = E_fused.reshape(B, N * K, D)

        H_backbone = align_to_backbone_space(tokens)
        H_backbone = self.backbone(H_backbone, E_graph)
        H_adapter = align_to_adapter_space(H_backbone)

        y_soh = self.aggregator(H_adapter)
        dy = self.residual_head(X[:, -1, :])
        return y_soh + dy


def align_to_backbone_space(tokens):
    """Abstract input alignment from adapter space to backbone space.

    tokens: [B, T, d_model] -> [B, T, backbone_hidden].
    The exact conversion is not expanded here.
    """
    raise NotImplementedError


def align_to_adapter_space(H_backbone):
    """Abstract output alignment from backbone space to adapter space.

    H_backbone: [B, T, backbone_hidden] -> [B, T, d_model].
    The exact conversion is not expanded here.
    """
    raise NotImplementedError
