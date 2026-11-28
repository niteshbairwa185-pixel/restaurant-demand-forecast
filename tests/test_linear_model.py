import numpy as np
import pandas as pd

from forecast import linear_model

HOLIDAYS = pd.to_datetime(["2016-01-11", "2016-02-11", "2016-03-21"])
STORE_LEVEL = {"air_a": 2.0, "air_b": 4.0}


def make_rows(dates, stores=("air_a", "air_b")):
    # log1p(visitors) = store level + 0.5 on weekends + 0.3 on holidays, no noise
    rows = []
    for day in dates:
        for store in stores:
            log_value = STORE_LEVEL[store]
            log_value += 0.5 if day.dayofweek >= 5 else 0.0
            log_value += 0.3 if day in HOLIDAYS else 0.0
            rows.append((store, day, np.expm1(log_value)))
    return pd.DataFrame(rows, columns=["air_store_id", "visit_date", "visitors"])


def make_calendar():
    dates = pd.date_range("2016-01-01", "2016-04-30")
    flags = [1 if day in HOLIDAYS else 0 for day in dates]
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