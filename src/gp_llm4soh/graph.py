"""Variable dependency graph construction and graph convolution.

Diagonal convention: set M_ii = 0 for all i, then add the identity
matrix once, so A = |C| * M + I has unit diagonal.
"""

import torch
import torch.nn as nn


def node_features(x_window):
    """Per-variable window statistics: mean, std, max, min.

    Args:
        x_window: Tensor of shape [B, L, N].
    Returns:
        Tensor of shape [B, N, 4].
    """
    mean = x_window.mean(dim=1)
    std = x_window.std(dim=1)
    vmax = x_window.max(dim=1).values
    vmin = x_window.min(dim=1).values
    return torch.stack([mean, std, vmax, vmin], dim=-1)


def pearson_corr(x_window):
    """Pairwise Pearson correlation across variables.

    Args:
        x_window: Tensor of shape [B, L, N].
    Returns:
        Correlation matrix of shape [B, N, N].
    """
    x = x_window - x_window.mean(dim=1, keepdim=True)
    cov = torch.einsum("bli,blj->bij", x, x) / x_window.size(1)
    std = x_window.std(dim=1, unbiased=False)
    denom = std.unsqueeze(-1) * std.unsqueeze(-2)
    C = cov / (denom + 1e-12)
    return torch.where(torch.isfinite(C), C, torch.zeros_like(C))


def pearson_p_value(C, L):
    """Two-sided p-value for the Pearson correlation test.

    Pseudocode:
        r = C[i, j]
        t = r * sqrt((L - 2) / (1 - r^2))
        p = 2 * sf(|t|, df = L - 2)

    Constant series produce undefined correlations; their p-value is set
    to 1 so that the corresponding edge is not selected.

    Args:
        C: Correlation matrix of shape [B, N, N].
        L: Window length used by the test.
    Returns:
        Two-sided p-value matrix of shape [B, N, N].
    """
    r = C.clamp(-1.0 + 1e-12, 1.0 - 1e-12)
    t = r * torch.sqrt((L - 2) / (1.0 - r ** 2))
    p = 2.0 * student_t_sf(t.abs(), df=L - 2)
    p = torch.where(torch.isfinite(C), p, torch.ones_like(p))
    return p


def significance_mask(C, L, p_threshold=0.05):
    """Binary mask from the two-sided Pearson significance test.

    Off-diagonal entries indicate statistically significant pairs.

    Args:
        C: Correlation matrix of shape [B, N, N].
        L: Window length used by the test.
        p_threshold: Two-sided significance level.
    Returns:
        Mask of shape [B, N, N].
    """
    p = pearson_p_value(C, L)
    return (p < p_threshold).float()


def adjacency(C, M):
    """Filtered adjacency matrix with a single self-loop term.

    M is defined on off-diagonal pairs; the diagonal of M is set to zero
    before adding the identity matrix once.

    Args:
        C: Correlation matrix of shape [B, N, N].
        M: Significance mask of shape [B, N, N].
    Returns:
        Adjacency matrix of shape [B, N, N].
    """
    N = C.size(-1)
    I = torch.eye(N, device=C.device).expand_as(C)
    M_off = M * (1.0 - I)
    return C.abs() * M_off + I


def normalized_adjacency(A, eps=1e-8):
    """Symmetric degree normalization.

    Args:
        A: Adjacency matrix of shape [B, N, N].
        eps: Numerical stability constant.
    Returns:
        Normalized adjacency matrix of shape [B, N, N].
    """
    D = A.sum(dim=-1)
    inv_sqrt = (D + eps).pow(-0.5)
    return inv_sqrt.unsqueeze(-1) * A * inv_sqrt.unsqueeze(-2)


def build_graph(x_window, L):
    """Node features and normalized adjacency for each window.

    At L = 2 the correlation test is not applied and only self-loops are
    retained.

    Args:
        x_window: Tensor of shape [B, L, N].
        L: Lookback length.
    Returns:
        Node features [B, N, 4] and normalized adjacency [B, N, N].
    """
    V = node_features(x_window)
    N = x_window.size(-1)
    if L == 2:
        A = torch.eye(N, device=x_window.device).expand(x_window.size(0), N, N)
    else:
        C = pearson_corr(x_window)
        M = significance_mask(C, L, 0.05)
        A = adjacency(C, M)
    A_hat = normalized_adjacency(A)
    return V, A_hat


class GCNLayer(nn.Module):
    """Single graph convolution layer."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.act = nn.ReLU()

    def forward(self, E, A_hat):
        return self.act(torch.bmm(A_hat, self.W(E)))


class GCNStack(nn.Module):
    """Two-layer graph convolution stack producing structural memory.

    The hidden width 64 is an illustrative configuration.
    """

    def __init__(self, in_dim=4, hidden_dim=64, out_dim=128):
        super().__init__()
        self.layer1 = GCNLayer(in_dim, hidden_dim)
        self.layer2 = GCNLayer(hidden_dim, out_dim)

    def forward(self, V, A_hat):
        E = self.layer1(V, A_hat)
        E = self.layer2(E, A_hat)
        return E
