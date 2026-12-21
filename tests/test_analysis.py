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

def make_days(days=30, rows_per_day=20, seed=0):
    rng = np.random.default_rng(seed)
    actual = rng.integers(5, 60, size=days * rows_per_day).astype(float)
    groups = np.repeat(np.arange(days), rows_per_day)
    return actual, groups, rng


def test_identical_models_have_no_difference():
    actual, groups, _ = make_days()
    pred = actual * 1.1
    estimate, low, high = analysis.bootstrap_rmsle_difference(actual, pred, pred, groups)
    assert estimate == 0 and low == 0 and high == 0


def test_a_clearly_better_model_gives_an_interval_above_zero():
    actual, groups, rng = make_days()
    good = actual * rng.normal(1.0, 0.05, size=actual.size)
    bad = actual * rng.normal(1.0, 0.5, size=actual.size)
    estimate, low, high = analysis.bootstrap_rmsle_difference(actual, bad, good, groups)
    assert estimate > 0 and low > 0 and low <= estimate <= high


def test_estimate_matches_the_plain_rmsle_difference():
    actual, groups, rng = make_days()
    pred_a = actual * rng.normal(1.0, 0.3, size=actual.size)
    pred_b = actual * rng.normal(1.0, 0.2, size=actual.size)
    estimate, _, _ = analysis.bootstrap_rmsle_difference(actual, pred_a, pred_b, groups)
    expected = metrics.rmsle(actual, pred_a) - metrics.rmsle(actual, pred_b)
    assert abs(estimate - expected) < 1e-9


def test_same_seed_gives_the_same_interval():
    actual, groups, rng = make_days()
    pred_a = actual * rng.normal(1.0, 0.3, size=actual.size)
    pred_b = actual * rng.normal(1.0, 0.2, size=actual.size)
    first = analysis.bootstrap_rmsle_difference(actual, pred_a, pred_b, groups, seed=5)
    second = analysis.bootstrap_rmsle_difference(actual, pred_a, pred_b, groups, seed=5)
    assert first == second    