"""Linear models on the log scale: log1p(visitors) = store + weekday + holiday (+ interactions).

Fitting on the log scale means the squared error the model minimises is the
same quantity as RMSLE, the competition metric.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def make_features(rows, calendar, interactions=False, holiday_split=False):
    """Features for every row, all known in advance (also for future days).

    interactions: add one category per store and weekday pair, so the weekday
        pattern can differ from store to store.
    holiday_split: use one flag for holidays on weekdays and another for
        holidays on weekends, so the two can have different effects.
    """
    flags = calendar.set_index("calendar_date")["holiday_flg"]
    holiday = rows["visit_date"].map(flags).fillna(0).to_numpy()
    weekday = rows["visit_date"].dt.day_of_week.to_numpy()

    features = pd.DataFrame({"air_store_id": rows["air_store_id"].to_numpy(), "weekday": weekday})
    if interactions:
        features["store_weekday"] = features["air_store_id"] + "_" + features["weekday"].astype(str)
    if holiday_split:
        features["holiday_weekday"] = holiday * (weekday < 5)
        features["holiday_weekend"] = holiday * (weekday >= 5)
    else:
        features["holiday"] = holiday
    return features


def fit_linear_log_model(train, calendar, interactions=False, holiday_split=False):
    """Fit on the training rows only and return the fitted pipeline.

    The pipeline remembers how its features were built, so predicting later
    uses the same options.
    """
    categories = ["air_store_id", "weekday"] + (["store_weekday"] if interactions else [])
    encode = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), categories)],
        remainder="passthrough",
    )
    model = Pipeline([("encode", encode), ("regression", LinearRegression())])
    features = make_features(train, calendar, interactions, holiday_split)
    model.fit(features, np.log1p(train["visitors"].to_numpy()))
    model.feature_options = {"interactions": interactions, "holiday_split": holiday_split}
    return model


def predict_linear_log_model(model, rows, calendar):
    """Predicted visitors (not log visitors), never below 0."""
    options = getattr(model, "feature_options", {})
    log_pred = model.predict(make_features(rows, calendar, **options))
    return np.clip(np.expm1(log_pred), 0, None)


def linear_log_model(train, valid, calendar, interactions=False, holiday_split=False):
    """Fit on `train`, predict `valid`; same shape of result as the baselines."""
    model = fit_linear_log_model(train, calendar, interactions, holiday_split)
    return predict_linear_log_model(model, valid, calendar)