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