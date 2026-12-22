"""Slice-based error analysis for the forecasts."""
import numpy as np
import pandas as pd


def log_residuals(actual, pred):
    """log1p(actual) - log1p(pred). Positive: the forecast was too low."""
    actual = np.asarray(actual, dtype=float)
    pred = np.clip(np.asarray(pred, dtype=float), 0, None)
    return np.log1p(actual) - np.log1p(pred)


def score_by_group(actual, pred, groups):
    """RMSLE, bias and row count for every group.

    `groups` holds one label per row (for example the weekday of that row).
    bias is the mean log residual: above 0 means the forecasts are too low on average.
    """
    residual = pd.Series(log_residuals(actual, pred))
    labels = pd.Series(np.asarray(groups))
    return residual.groupby(labels).agg(
        rows="size",
        bias="mean",
        rmsle=lambda r: float(np.sqrt(np.mean(r**2))),
    )


def bootstrap_rmsle_difference(actual, pred_a, pred_b, groups, n_boot=2000, seed=0):
    """RMSLE of model A minus RMSLE of model B, with a 95% bootstrap interval.

    A positive difference means model B is better. Rows that share a group
    (for example the same date) are resampled together, because rows of one
    day are not independent of each other.

    Returns (difference, low, high).
    """
    frame = pd.DataFrame(
        {
            "a": log_residuals(actual, pred_a) ** 2,
            "b": log_residuals(actual, pred_b) ** 2,
            "n": 1.0,
            "group": np.asarray(groups),
        }
    )
    per_group = frame.groupby("group")[["a", "b", "n"]].sum()
    a = per_group["a"].to_numpy()
    b = per_group["b"].to_numpy()
    n = per_group["n"].to_numpy()

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per_group), size=(n_boot, len(per_group)))
    rows = n[picks].sum(axis=1)
    diffs = np.sqrt(a[picks].sum(axis=1) / rows) - np.sqrt(b[picks].sum(axis=1) / rows)

    estimate = np.sqrt(a.sum() / n.sum()) - np.sqrt(b.sum() / n.sum())
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(estimate), float(low), float(high)