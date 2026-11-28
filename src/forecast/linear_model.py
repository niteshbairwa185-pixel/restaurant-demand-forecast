"""A first model: log1p(visitors) = store effect + weekday effect + holiday effect.

Fitting on the log scale means the squared error the model minimises is the
same quantity as RMSLE, the competition metric.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def make_features(rows, calendar):
    """Store, weekday and holiday flag for every row.

    The weekday and the holiday flag come from the calendar, so they are
    known in advance, also for days in the future.
    """
    holiday = calendar.set_index("calendar_date")["holiday_flg"]
    return pd.DataFrame(
        {
            "air_store_id": rows["air_store_id"].to_numpy(),
            "weekday": rows["visit_date"].dt.dayofweek.to_numpy(),
            "holiday": rows["visit_date"].map(holiday).fillna(0).to_numpy(),
        }
    )


def fit_linear_log_model(train, calendar):
    """Fit the model on the training rows only and return the fitted pipeline."""
    encode = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), ["air_store_id", "weekday"])],
        remainder="passthrough",
    )
    model = Pipeline([("encode", encode), ("regression", LinearRegression())])
    model.fit(make_features(train, calendar), np.log1p(train["visitors"].to_numpy()))
    return model


def predict_linear_log_model(model, rows, calendar):
    """Predicted visitors (not log visitors), never below 0."""
    log_pred = model.predict(make_features(rows, calendar))
    return np.clip(np.expm1(log_pred), 0, None)


def linear_log_model(train, valid, calendar):
    """Fit on `train`, predict `valid`; same shape of result as the baselines."""
    model = fit_linear_log_model(train, calendar)
    return predict_linear_log_model(model, valid, calendar)
    