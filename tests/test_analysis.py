import numpy as np

from forecast import analysis, metrics


def test_residual_sign_shows_too_low_and_too_high_forecasts():
    residual = analysis.log_residuals([100, 10], [50, 20])
    assert residual[0] > 0      # forecast 50 for 100: too low
    assert residual[1] < 0      # forecast 20 for 10: too high


def test_group_table_has_rows_bias_and_rmsle():
    actual = [10, 10, 100, 100]
    pred = [10, 20, 100, 50]
    table = analysis.score_by_group(actual, pred, ["a", "a", "b", "b"])
    assert list(table["rows"]) == [2, 2]
    assert table.loc["a", "bias"] < 0 < table.loc["b", "bias"]
    assert abs(table.loc["a", "rmsle"] - np.sqrt(0.647**2 / 2)) < 1e-2


def test_groups_together_give_the_overall_rmsle():
    actual = [10, 10, 100, 100, 30]
    pred = [10, 20, 100, 50, 33]
    table = analysis.score_by_group(actual, pred, ["a", "a", "b", "b", "b"])
    overall = np.sqrt((table["rows"] * table["rmsle"] ** 2).sum() / table["rows"].sum())
    assert abs(overall - metrics.rmsle(actual, pred)) < 1e-9


def test_negative_predictions_are_treated_as_zero():
    assert np.isfinite(analysis.log_residuals([5], [-3])).all()