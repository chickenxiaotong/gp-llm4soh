"""Single-fold, single-seed training entry point.

This entry covers one fold and one seed. The full protocol repeats it
over the three seeds and then averages per-cell RMSE across seeds.

Pseudocode:
    load preprocessed windows, targets, and cell IDs
    build model, optimizer, scheduler
    for each epoch:
        train_epoch on optimization-training cells
        validate on validation cells
        keep best checkpoint by validation loss
    evaluate the best checkpoint on held-out test cells
    return per-cell RMSE mapped by cell ID for this fold and seed
"""

import argparse
import torch

from trainer import Trainer, per_cell_rmse
from model import GP_LLM4SOH


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="windows.npz")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_loader = load_split(args.data, "train")
    val_loader = load_split(args.data, "validation")
    test_loader = load_split(args.data, "test")

    model = GP_LLM4SOH(N=8, d_model=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    trainer = Trainer(model, optimizer, scheduler, device)

    best_loss = float("inf")
    for epoch in range(args.epochs):
        trainer.train_epoch(train_loader)
        val_loss = trainer.validate(val_loader)
        if val_loss < best_loss:
            best_loss = val_loss
            trainer.save_checkpoint("best.pt")

    trainer.load_checkpoint("best.pt")
    predictions_by_cell, targets_by_cell = evaluate_per_cell(trainer, test_loader)
    per_cell = per_cell_rmse(predictions_by_cell, targets_by_cell)
    for cell_id, rmse in sorted(per_cell.items()):
        print(f"{cell_id}: {rmse:.6f}")


def load_split(data_path, split):
    """Load windows, targets, and cell IDs for one split."""
    raise NotImplementedError


def evaluate_per_cell(trainer, test_loader):
    """Run the best checkpoint on held-out test cells.

    Returns a dict mapping cell_id to predicted SOH and a dict mapping
    cell_id to target SOH.
    """
    raise NotImplementedError


if __name__ == "__main__":
    main()
