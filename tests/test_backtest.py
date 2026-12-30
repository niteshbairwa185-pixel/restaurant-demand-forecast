import numpy as np
import pandas as pd
import pytest

from forecast import backtest
from forecast.backtest import score_cutoff


def make_df(start="2016-01-01", end="2016-12-31"):
    dates = pd.date_range(start, end)
    return pd.DataFrame({"air_store_id": "air_a", "visit_date": dates, "visitors": 10.0})


def test_cutoffs_are_spaced_and_the_newest_window_ends_on_the_last_date():
    windows = list(backtest.rolling_origin_splits(make_df(), horizon_days=30, step_days=10, n_windows=4))
    cutoffs = [cutoff for _, _, cutoff in windows]
    assert cutoffs == list(pd.to_datetime(["2016-11-01", "2016-11-11", "2016-11-21", "2016-12-01"]))
    assert windows[-1][1]["visit_date"].max() == pd.Timestamp("2016-12-31")


def test_every_window_trains_on_the_past_and_validates_on_the_next_days():
    for train, valid, cutoff in backtest.rolling_origin_splits(make_df(), horizon_days=30, step_days=10, n_windows=4):
        assert train["visit_date"].max() == cutoff
        assert valid["visit_date"].min() == cutoff + pd.Timedelta(days=1)
        assert valid["visit_date"].nunique() == 30
        assert set(train["visit_date"]).isdisjoint(set(valid["visit_date"]))


def test_too_little_history_raises():
    short = make_df(end="2016-06-30")
    with pytest.raises(ValueError, match="not enough history"):
        list(backtest.rolling_origin_splits(short, horizon_days=39, step_days=14, n_windows=8))


def test_invalid_options_raise():
    with pytest.raises(ValueError, match="at least 1"):
        list(backtest.rolling_origin_splits(make_df(), n_windows=0))


def test_run_backtest_gives_one_row_per_window_and_model():
    models = {
        "constant 10": lambda train, valid: np.full(len(valid), 10.0),
        "constant 5": lambda train, valid: np.full(len(valid), 5.0),
    }

    results = backtest.run_backtest(
        make_df(),
        models,
        horizon_days=30,
        step_days=10,
        n_windows=4,
    )

    assert len(results) == 8
    assert set(results["model"]) == {"constant 10", "constant 5"}
    assert (
        results.loc[results["model"] == "constant 10", "rmsle"] == 0
    ).all()


def test_score_cutoff_hides_the_future_from_models():
    seen = {}

    def spy(train, valid):
        seen["last_train_date"] = train["visit_date"].max()
        seen["valid_columns"] = list(valid.columns)

        return np.full(len(valid), 10.0)

    result = score_cutoff(
        make_df(),
        {"spy": spy},
        cutoff="2016-04-22",
        horizon_days=39,
    )

    assert seen["last_train_date"] == pd.Timestamp("2016-04-22")
    assert "visitors" not in seen["valid_columns"]
    assert result.loc[0, "rows"] == 39


def test_summary_counts_the_windows_a_model_wins():
    results = pd.DataFrame(
        {
            "window": [1, 2, 3, 1, 2, 3],
            "model": ["ref", "ref", "ref", "m", "m", "m"],
            "rmsle": [0.5, 0.6, 0.7, 0.4, 0.65, 0.5],
        }
    )
    summary = backtest.summarize_backtest(results, reference="ref")
    assert summary.loc["m", "windows better than reference"] == 2
    assert abs(summary.loc["m", "mean gain vs reference"] - (0.1 - 0.05 + 0.2) / 3) < 1e-9
    assert summary.loc["ref", "mean gain vs reference"] == 0