"""Composite loss with data term and domain-knowledge regularizers."""

import torch
import torch.nn.functional as F


def smooth_l1(pred, target, beta=0.1):
    """Smooth L1 data term."""
    return F.smooth_l1_loss(pred, target, beta=beta)


def bound_penalty(pred, low=0.5, high=1.05):
    """One-sided quadratic boundary penalty."""
    over = torch.clamp(pred - high, min=0) ** 2
    under = torch.clamp(low - pred, min=0) ** 2
    return (over + under).mean()


def mono_penalty(pred, target, eps_true=0.005, eps_pred=0.001):
    """Pairwise ranking penalty over mini-batch pairs."""
    yi = target.unsqueeze(1)
    yj = target.unsqueeze(0)
    M = (yi - yj > eps_true).float()
    pi = pred.unsqueeze(1)
    pj = pred.unsqueeze(0)
    hinge = torch.clamp(-(pi - pj) + eps_pred, min=0)
    return (M * hinge).sum() / (M.sum() + 1e-8)


def total_loss(pred, target):
    """Composite training objective."""
    return smooth_l1(pred, target) + 0.15 * (
        bound_penalty(pred) + mono_penalty(pred, target)
    )
