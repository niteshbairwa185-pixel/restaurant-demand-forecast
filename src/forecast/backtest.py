"""Rolling-origin backtesting: evaluate models on several forecast origins."""
import pandas as pd

from forecast.metrics import mae, rmsle


def rolling_origin_splits(
    df, horizon_days=39, step_days=14, n_windows=8, min_train_days=120, date_col="visit_date"
):
    """Yield (train, valid, cutoff) for several forecast origins, oldest first.

    The newest window ends on the last date of `df`. Every older window moves
    the cutoff back by `step_days`. Each window trains on all data up to its
    cutoff and validates on the next `horizon_days` days.
    """
    if horizon_days < 1 or step_days < 1 or n_windows < 1:
        raise ValueError("horizon_days, step_days and n_windows must be at least 1")

    first_date = df[date_col].min()
    newest_cutoff = df[date_col].max() - pd.Timedelta(days=horizon_days)
    cutoffs = [newest_cutoff - pd.Timedelta(days=step_days * k) for k in range(n_windows)][::-1]
    if (cutoffs[0] - first_date).days + 1 < min_train_days:
        raise ValueError("not enough history for that many windows")

    for cutoff in cutoffs:
        end = cutoff + pd.Timedelta(days=horizon_days)
        train = df[df[date_col] <= cutoff]
        valid = df[(df[date_col] > cutoff) & (df[date_col] <= end)]
        yield train, valid, cutoff


def score_models(train, valid, models):
    """Score every model on one window. Returns one row per model.

    Models get `valid` without the `visitors` column, so they cannot read the
    values they are asked to predict.
    """
    inputs = valid.drop(columns="visitors")
    rows = []
    for name, predict in models.items():
        pred = predict(train, inputs)
        rows.append(
            {
                "model": name,
                "rmsle": rmsle(valid["visitors"], pred),
                "mae": mae(valid["visitors"], pred),
                "rows": len(valid),
                "stores": valid["air_store_id"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def score_cutoff(df, models, cutoff, horizon_days=39, date_col="visit_date"):
    """Train on data up to `cutoff` and score the next `horizon_days` days."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=horizon_days)
    train = df[df[date_col] <= cutoff]
    valid = df[(df[date_col] > cutoff) & (df[date_col] <= end)]
    if train.empty or valid.empty:
        raise ValueError("no training or validation rows for this cutoff")
    results = score_models(train, valid, models)
    results.insert(0, "cutoff", cutoff)
    return results


def run_backtest(df, models, **split_options):
    """Score every model on every window.

    `models` maps a name to a function predict(train, valid) that returns one
    prediction per row of `valid`. Returns one row per window and model.
    """
    results = []
    for window, (train, valid, cutoff) in enumerate(rolling_origin_splits(df, **split_options), start=1):
        scores = score_models(train, valid, models)
        scores.insert(0, "cutoff", cutoff)
        scores.insert(0, "window", window)
        results.append(scores)
    return pd.concat(results, ignore_index=True)


def summarize_backtest(results, reference):
    """Mean and spread of the RMSLE per model, and how each model compares with `reference`."""
    wide = results.pivot(index="window", columns="model", values="rmsle")
    summary = pd.DataFrame({"mean RMSLE": wide.mean(), "std across windows": wide.std()})
    gain = wide.rsub(wide[reference], axis=0)       # reference minus model, window by window
    summary["mean gain vs reference"] = gain.mean()
    summary["windows better than reference"] = (gain > 0).sum()
    return summary.sort_values("mean RMSLE")