"""Training, validation selection, and per-cell test aggregation."""

import os
import torch
import torch.nn as nn

from losses import total_loss


class Trainer:
    """Training and evaluation flow for illustrative purposes."""

    def __init__(self, model, optimizer, scheduler, device):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

    def train_epoch(self, dataloader):
        """One training epoch over optimization-training cells."""
        self.model.train()
        total = 0.0
        for X, y in dataloader:
            X = X.to(self.device)
            y = y.to(self.device)
            self.optimizer.zero_grad()
            pred = self.model(X, L=X.size(1))
            loss = total_loss(pred, y)
            loss.backward()
            self.optimizer.step()
            total += loss.item() * X.size(0)
        self.scheduler.step()
        return total / len(dataloader.dataset)

    @torch.no_grad()
    def validate(self, dataloader):
        """Validation pass used for checkpoint selection."""
        self.model.eval()
        total = 0.0
        for X, y in dataloader:
            X = X.to(self.device)
            y = y.to(self.device)
            pred = self.model(X, L=X.size(1))
            total += ((pred - y) ** 2).sum().item()
        return (total / len(dataloader.dataset)) ** 0.5

    def save_checkpoint(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load_checkpoint(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))


def per_cell_rmse(predictions_by_cell, targets_by_cell):
    """Per-cell RMSE mapped by cell ID.

    Pseudocode:
        for each cell_id:
            m = sqrt(mean((pred[cell_id] - target[cell_id])^2))
        return {cell_id: m}
    """
    per_cell = {}
    for cell_id, pred in predictions_by_cell.items():
        target = targets_by_cell[cell_id]
        per_cell[cell_id] = float(((pred - target) ** 2).mean() ** 0.5)
    return per_cell


def aggregate_over_seeds(per_seed_results):
    """Average per-cell RMSE over seeds, then summarize across cells.

    Input is a list of dicts, one per seed, mapping cell_id to RMSE.
    Cells are aligned by cell_id rather than by list position.

    Pseudocode:
        for each cell i:
            m_bar_i = mean over seeds of m_{i,s}
        mean_cell = mean over cells of m_bar_i
        sd_cell   = std over cells of m_bar_i
    """
    cell_ids = sorted(per_seed_results[0].keys())
    per_cell = {}
    for cell_id in cell_ids:
        vals = [r[cell_id] for r in per_seed_results]
        per_cell[cell_id] = sum(vals) / len(vals)
    mean_cell = sum(per_cell.values()) / len(per_cell)
    var_cell = sum(
        (m - mean_cell) ** 2 for m in per_cell.values()
    ) / len(per_cell)
    return mean_cell, var_cell ** 0.5
