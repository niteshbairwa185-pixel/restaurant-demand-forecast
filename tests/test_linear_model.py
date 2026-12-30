import numpy as np
import pandas as pd

from forecast import linear_model
from forecast.metrics import rmsle

HOLIDAYS = pd.to_datetime(["2016-01-11", "2016-02-11", "2016-03-21"])
STORE_LEVEL = {"air_a": 2.0, "air_b": 4.0}


def make_rows(dates, stores=("air_a", "air_b")):
    # log1p(visitors) = store level + 0.5 on weekends + 0.3 on holidays, no noise
    rows = []
    for day in dates:
        for store in stores:
            log_value = STORE_LEVEL[store]
            log_value += 0.5 if day.day_of_week >= 5 else 0.0
            log_value += 0.3 if day in HOLIDAYS else 0.0
            rows.append((store, day, np.expm1(log_value)))
    return pd.DataFrame(rows, columns=["air_store_id", "visit_date", "visitors"])


def make_calendar(holidays=HOLIDAYS):
    dates = pd.date_range("2016-01-01", "2016-04-30")
    flags = [1 if day in holidays else 0 for day in dates]
    return pd.DataFrame({"calendar_date": dates, "holiday_flg": flags})


def test_model_recovers_store_weekday_and_holiday_effects():
    train = make_rows(pd.date_range("2016-01-04", "2016-03-13"))
    valid = make_rows(pd.date_range("2016-03-14", "2016-03-27"))   # contains the holiday 2016-03-21
    pred = linear_model.linear_log_model(train, valid, make_calendar())
    assert np.allclose(pred, valid["visitors"].to_numpy(), rtol=1e-3)


def test_holiday_raises_the_prediction_by_the_learned_factor():
    train = make_rows(pd.date_range("2016-01-04", "2016-03-13"))
    calendar = make_calendar()
    model = linear_model.fit_linear_log_model(train, calendar)
    days = pd.DataFrame(
        {
            "air_store_id": ["air_a", "air_a"],
            "visit_date": pd.to_datetime(["2016-03-21", "2016-03-28"]),   # holiday Monday, normal Monday
            "visitors": [0, 0],
        }
    )
    holiday_pred, normal_pred = linear_model.predict_linear_log_model(model, days, calendar)
    assert abs(np.log1p(holiday_pred) - np.log1p(normal_pred) - 0.3) < 1e-3


def test_unknown_store_does_not_break_and_predictions_are_never_negative():
    train = make_rows(pd.date_range("2016-01-04", "2016-03-13"))
    valid = pd.DataFrame(
        {
            "air_store_id": ["air_a", "air_new"],
            "visit_date": pd.to_datetime(["2016-03-14", "2016-03-14"]),
            "visitors": [0, 0],
        }
    )
    pred = linear_model.linear_log_model(train, valid, make_calendar())
    assert len(pred) == 2
    assert np.all(np.isfinite(pred)) and np.all(pred >= 0)


def test_dates_missing_from_the_calendar_count_as_normal_days():
    calendar = make_calendar()
    rows = make_rows(pd.date_range("2016-05-02", periods=2))   # after the last calendar date
    features = linear_model.make_features(rows, calendar)
    assert list(features["holiday"]) == [0, 0, 0, 0]


def make_opposite_stores(dates):
    # store a is busy on weekdays, store b on weekends: no single weekday effect fits both
    rows = []
    for day in dates:
        weekend = day.day_of_week >= 5
        rows.append(("air_a", day, np.expm1(2.0 if weekend else 4.0)))
        rows.append(("air_b", day, np.expm1(4.0 if weekend else 2.0)))
    return pd.DataFrame(rows, columns=["air_store_id", "visit_date", "visitors"])


def test_interactions_capture_store_specific_weekday_patterns():
    train = make_opposite_stores(pd.date_range("2016-01-04", "2016-03-13"))
    valid = make_opposite_stores(pd.date_range("2016-03-14", "2016-03-27"))
    calendar = make_calendar(holidays=[])
    additive = linear_model.linear_log_model(train, valid, calendar)
    crossed = linear_model.linear_log_model(train, valid, calendar, interactions=True)
    assert rmsle(valid["visitors"], additive) > 0.5
    assert np.allclose(crossed, valid["visitors"].to_numpy(), rtol=1e-3)


def test_unseen_store_and_weekday_pair_falls_back_to_the_additive_effects():
    train = make_rows(pd.date_range("2016-01-04", "2016-03-13"))
    train = train[~((train["air_store_id"] == "air_b") & (train["visit_date"].dt.day_of_week == 6))]
    valid = pd.DataFrame(
        {
            "air_store_id": ["air_b"],
            "visit_date": pd.to_datetime(["2016-03-20"]),    # a Sunday that air_b never had in training
            "visitors": [0],
        }
    )
    pred = linear_model.linear_log_model(train, valid, make_calendar(), interactions=True)
    assert np.isfinite(pred).all() and pred[0] > 0


def test_holiday_split_learns_different_effects_for_weekday_and_weekend_holidays():
    # +0.3 on a holiday during the week, -0.2 on a holiday at the weekend (plus the usual +0.5)
    holidays = pd.to_datetime(["2016-01-11", "2016-02-11", "2016-01-24", "2016-02-13", "2016-03-21", "2016-03-26"])
    rows = []
    for day in pd.date_range("2016-01-04", "2016-03-27"):
        for store in ("air_a", "air_b"):
            log_value = STORE_LEVEL[store] + (0.5 if day.day_of_week >= 5 else 0.0)
            if day in holidays:
                log_value += -0.2 if day.day_of_week >= 5 else 0.3
            rows.append((store, day, np.expm1(log_value)))
    data = pd.DataFrame(rows, columns=["air_store_id", "visit_date", "visitors"])
    calendar = make_calendar(holidays=holidays)
    train = data[data["visit_date"] <= "2016-03-13"]
    valid = data[data["visit_date"] > "2016-03-13"]       # contains one weekday and one weekend holiday
    pred = linear_model.linear_log_model(train, valid, calendar, holiday_split=True)
    assert np.allclose(pred, valid["visitors"].to_numpy(), rtol=1e-3)


def test_feature_columns_follow_the_options():
    rows = make_rows(pd.date_range("2016-01-04", periods=3))
    calendar = make_calendar()
    plain = linear_model.make_features(rows, calendar)
    crossed = linear_model.make_features(rows, calendar, interactions=True, holiday_split=True)
    assert list(plain.columns) == ["air_store_id", "weekday", "holiday"]
    assert list(crossed.columns) == ["air_store_id", "weekday", "store_weekday", "holiday_weekday", "holiday_weekend"]
    assert crossed["store_weekday"].iloc[0] == "air_a_0"