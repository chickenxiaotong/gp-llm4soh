"""Gated structural retrieval for the frozen sequence backbone."""

import math
import torch
import torch.nn as nn


class GatedStructuralRetrieval(nn.Module):
    """Retrieve graph structural evidence into evolving hidden states.

    Query comes from the evolving hidden state H.
    Key and Value come from the structural memory E_graph.
    Multi-head attention projects to n_heads * d_k and merges back
    through an output projection.
    """

    def __init__(self, d_model=128, d_k=32, n_heads=8):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.n_heads = n_heads
        self.inner_dim = n_heads * d_k
        self.W_q = nn.Linear(d_model, self.inner_dim)
        self.W_k = nn.Linear(d_model, self.inner_dim)
        self.W_v = nn.Linear(d_model, self.inner_dim)
        self.W_o = nn.Linear(self.inner_dim, d_model)
        self.W_gate = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def _split_heads(self, x):
        """[B, T, n_heads * d_k] -> [B, n_heads, T, d_k]."""
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x):
        """[B, n_heads, T, d_k] -> [B, T, n_heads * d_k]."""
        B, _, T, _ = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, self.inner_dim)

    def forward(self, H, E_graph):
        Q = self._split_heads(self.W_q(H))
        K = self._split_heads(self.W_k(E_graph))
        V = self._split_heads(self.W_v(E_graph))

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = torch.softmax(scores, dim=-1)
        A_out = self.W_o(self._merge_heads(torch.matmul(attn, V)))

        G = torch.sigmoid(self.W_gate(torch.cat([H, A_out], dim=-1)))
        H_fuse = G * A_out
        H_new = self.norm(H_fuse + H)
        return H_new
