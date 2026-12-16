"""Preprocessing entry point producing sliding-window tensors.

Pseudocode:
    read train, validation, and test cells with cell_id and SOH
    keep = prune_features(train cells)
    mode = normalization_by_dataset[dataset]
    nominal_window = sg_window_by_dataset[dataset]
    stats = fit_scaler(train cells, mode=mode)
    for each target index t in each split:
        preprocess_history(features, t, L, nominal_window)
        apply training-fitted scaler
        target = soh[t]
    save windows, targets, cell IDs, and the fitted scaler
"""

import argparse
import numpy as np

from data import (
    prune_features,
    normalization_by_dataset,
    sg_window_by_dataset,
    fit_scaler,
    build_windows,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--lookback", type=int, default=10)
    parser.add_argument("--out", type=str, default="windows.npz")
    return parser.parse_args()


def main():
    args = parse_args()

    mode = normalization_by_dataset(args.dataset)
    nominal_window = sg_window_by_dataset(args.dataset)

    train_records = read_records(args.dataset, split="train")
    val_records = read_records(args.dataset, split="validation")
    test_records = read_records(args.dataset, split="test")

    keep = prune_features([r["features"] for r in train_records])
    train_records = [trim_features(r, keep) for r in train_records]
    val_records = [trim_features(r, keep) for r in val_records]
    test_records = [trim_features(r, keep) for r in test_records]

    stats = fit_scaler(
        [r["features"] for r in train_records], mode=mode
    )

    outputs = {}
    for split, records in (
        ("train", train_records),
        ("validation", val_records),
        ("test", test_records),
    ):
        windows, targets, cell_ids = [], [], []
        for rec in records:
            w, y = build_windows(
                rec["features"],
                rec["soh"],
                L=args.lookback,
                nominal_window=nominal_window,
                scaler=stats,
            )
            windows.append(w)
            targets.append(y)
            cell_ids.extend([rec["cell_id"]] * len(y))
        outputs[f"{split}_windows"] = np.concatenate(windows, axis=0)
        outputs[f"{split}_targets"] = np.concatenate(targets, axis=0)
        outputs[f"{split}_cell_ids"] = np.array(cell_ids)

    outputs["scaler_lo"] = stats["lo"]
    outputs["scaler_hi"] = stats["hi"]
    if stats["mode"] == "zscore":
        outputs["scaler_mean"] = stats["mean"]
        outputs["scaler_std"] = stats["std"]
    else:
        outputs["scaler_min"] = stats["min"]
        outputs["scaler_max"] = stats["max"]

    np.savez(args.out, **outputs)


def read_records(dataset, split):
    """Load per-cell records: cell_id, features, soh."""
    raise NotImplementedError


def trim_features(record, keep):
    """Select retained feature channels for a cell record."""
    record = dict(record)
    record["features"] = record["features"][:, keep]
    return record


if __name__ == "__main__":
    main()
