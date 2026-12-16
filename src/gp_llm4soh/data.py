"""Per-target causal preprocessing and sliding-window construction.

The preprocessing follows the paper's causal description:

1. Feature pruning on optimization-training cells.
2. For each target cycle, restrict the available history to cycles
   before the target.
3. Causal interpolation inside the historical window [c-L, c-1].
4. Causal adaptive Savitzky-Golay filtering over the allowed history
   before the target.
5. Take the last L cycles of the filtered history.
6. Apply the training-fitted clipping and normalization.

The interpolation range and the SG filtering range are different:
interpolation uses the historical window [c-L, c-1], while SG filtering
uses the allowed history before the target with window bounded by
min(nominal_window, number of available historical cycles).

Normalization mode and SG nominal window are dataset-specific and are
read from the configuration through the helpers below.

Using zero-based indexing, the paper's target cycle c = L + 1
corresponds to code index t = L.
"""

import numpy as np

NORMALIZATION_BY_DATASET = {
    "Stanford": "zscore",
    "Stanford_2": "zscore",
    "SDU": "minmax",
    "Tongji": "minmax",
}

SG_WINDOW_BY_DATASET = {
    "Stanford": 11,
    "Stanford_2": 11,
    "SDU": 15,
    "Tongji": 31,
}


def normalization_by_dataset(dataset):
    """Return the normalization mode configured for the dataset."""
    return NORMALIZATION_BY_DATASET[dataset]


def sg_window_by_dataset(dataset):
    """Return the SG nominal window configured for the dataset."""
    return SG_WINDOW_BY_DATASET[dataset]


def prune_features(train_cells, variance_threshold=1e-5):
    """Drop channels that are entirely missing or near-constant.

    Fitted on optimization-training cells only; the retained feature set
    is then fixed for validation and test cells.
    """
    stacked = np.concatenate(train_cells, axis=0)
    keep = []
    for j in range(stacked.shape[1]):
        col = stacked[:, j]
        if np.all(np.isnan(col)):
            continue
        if np.nanvar(col) < variance_threshold:
            continue
        keep.append(j)
    return keep


def causal_interpolate(series):
    """Causal interpolation along the time axis for a single channel.

    Pseudocode:
        for each missing index t:
            if there is a valid value before t and a valid value after t:
                linearly interpolate between the nearest valid neighbours
            elif there is a valid value before t only:
                carry forward the last valid value
            else:
                leave missing

    Missing values at the left boundary, with no valid value before
    them, are left missing. A channel with no valid value at all is left
    missing. The caller passes only the historical window [c-L, c-1], so
    this routine never sees observations after the target cycle.
    """
    x = np.asarray(series, dtype=float).copy()
    valid = ~np.isnan(x)
    idx = np.arange(len(x))
    if valid.sum() == 0:
        return x
    first_valid = idx[valid][0]
    x[first_valid:] = np.interp(idx[first_valid:], idx[valid], x[valid])
    last_valid = idx[valid][-1]
    x[last_valid + 1:] = x[last_valid]
    return x


def adaptive_savgol_window(nominal, n_history):
    """Largest odd integer not exceeding min(nominal, n_history).

    The history length n_history equals the number of available
    historical cycles before the target cycle, which is c - 1.
    """
    upper = min(nominal, n_history)
    w = upper if upper % 2 == 1 else upper - 1
    return max(w, 1)


def causal_savgol(series, nominal_window, polyorder=1):
    """Causal Savitzky-Golay smoothing for a single channel.

    The caller passes the allowed history before the target cycle. The
    adaptive window is the largest odd integer not exceeding
    min(nominal_window, n_history), where n_history is the length of
    the allowed history.

    Pseudocode:
        w = adaptive_savgol_window(nominal_window, len(history))
        filtered = savgol_filter(
            history, window_length=w, polyorder=1, mode="interp"
        )

    Right-boundary handling uses the polynomial fit at the boundary
    positions through mode="interp". When the history is shorter than
    the window, the history is returned unchanged. Missing values in
    the input are expected to have been handled by causal_interpolate
    before this call.
    """
    x = np.asarray(series, dtype=float)
    w = adaptive_savgol_window(nominal_window, len(x))
    if w <= polyorder or len(x) < w:
        return x
    return savgol_filter(x, window_length=w, polyorder=polyorder, mode="interp")


def fit_scaler(train_cells, mode="zscore", low_pct=0.1, high_pct=99.9):
    """Fit clipping thresholds and normalization statistics on training cells.

    The clipping thresholds are applied before the normalization. The
    normalization mode is selected by the dataset configuration.
    """
    stacked = np.concatenate(train_cells, axis=0)
    lo = np.percentile(stacked, low_pct, axis=0)
    hi = np.percentile(stacked, high_pct, axis=0)
    clipped = np.clip(stacked, lo, hi)
    stats = {"lo": lo, "hi": hi, "mode": mode}
    if mode == "zscore":
        stats["mean"] = np.nanmean(clipped, axis=0)
        stats["std"] = np.nanstd(clipped, axis=0) + 1e-8
    elif mode == "minmax":
        stats["min"] = np.nanmin(clipped, axis=0)
        stats["max"] = np.nanmax(clipped, axis=0) + 1e-8
    return stats


def apply_scaler(cells, stats):
    """Apply frozen clipping and normalization."""
    out = []
    for cell in cells:
        x = np.clip(cell, stats["lo"], stats["hi"])
        if stats["mode"] == "zscore":
            x = (x - stats["mean"]) / stats["std"]
        else:
            x = (x - stats["min"]) / (stats["max"] - stats["min"])
        out.append(x)
    return out


def coulombic_efficiency(q_discharge, q_charge):
    """Lagged capacity-derived CE feature for t in [c-L, c-1].

    Capacity measurements from the target cycle c are excluded.
    """
    return q_discharge / (q_charge + 1e-12)


def preprocess_history(features, t, L, nominal_window, polyorder=1):
    """Causal preprocessing for one target index t using only history.

    Pseudocode:
        history = features[:t]
        history = interpolate_within_allowed_windows(history, L)
        filtered = adaptive_savgol_on_history(
            history, nominal_window, polyorder
        )
        window = filtered[-L:]

    Interpolation uses the historical window [c-L, c-1]; SG filtering
    uses the allowed history before the target with window bounded by
    min(nominal_window, number of available historical cycles).
    """
    history = np.asarray(features[:t], dtype=float)

    interpolated = history.copy()
    start = max(0, len(history) - L)
    for j in range(interpolated.shape[1]):
        interpolated[start:, j] = causal_interpolate(
            history[start:, j]
        )

    filtered = np.zeros_like(interpolated)
    for j in range(interpolated.shape[1]):
        filtered[:, j] = causal_savgol(
            interpolated[:, j], nominal_window, polyorder
        )

    return filtered[-L:]


def build_windows(features, soh, L=10, nominal_window=11, polyorder=1,
                  scaler=None):
    """Build per-target windows with causal preprocessing.

    Zero-based indexing:
        for t in range(L, len(features)):
            window = preprocess_history(features, t, L, nominal_window)
            target = soh[t]
    The paper's target cycle c = L + 1 corresponds to t = L.
    """
    windows, targets = [], []
    for t in range(L, len(features)):
        window = preprocess_history(
            features, t, L, nominal_window, polyorder
        )
        if scaler is not None:
            window = apply_scaler([window], scaler)[0]
        windows.append(window)
        targets.append(soh[t])
    if not windows:
        return (
            np.empty((0, L, features.shape[1])),
            np.empty((0,)),
        )
    return np.stack(windows), np.stack(targets)
