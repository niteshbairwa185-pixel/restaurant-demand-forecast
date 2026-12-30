# Restaurant Visitor Forecasting
[![Tests](https://github.com/niteshbairwa185-pixel/restaurant-demand-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/niteshbairwa185-pixel/restaurant-demand-forecast/actions/workflows/tests.yml)

Forecast daily visitors for about 800 Japanese restaurants for the next 39 days, using the Recruit Restaurant Visitor Forecasting data from Kaggle.

## Problem
- **Task:** predict `visitors` for every restaurant and day in the test period
- **Horizon:** 39 days (2017-04-23 to 2017-05-31)
- **Metric:** RMSLE (also reported: MAE)
- **Validation:** the last 39 days of the training data, so the model is tested only on days it has not seen

## Data at a glance
| Item | Value |
|---|---|
| Training rows / stores | 252,108 rows, 829 stores |
| Training period | 2016-01-01 to 2017-04-22 |
| Test set | 39 days, 821 stores, 32,019 rows (2017-04-23 to 2017-05-31) |
| Missing store-days (inside each store's own span) | 44,171 (coverage 85.1%) |
| Visitors per store-day | median 17, mean 21.0, max 877 |

## What the exploratory analysis found
1. Weekday matters: relative to each store's own average, Saturday is the busiest day (1.27) and Monday the quietest (0.80).
2. Most missing rows look like closed days, not lost data: 279 stores are missing one weekday more than 80% of the time (mostly Sunday or Monday), and rows are missing 32.6% of the time on holidays versus 13.7% on normal days.
3. The jump in total visitors on 2016-07-01 comes from the data, not from demand: the number of stores with a row jumped from 293 to 757 while the average per store stayed flat.
4. There is a weekly pattern: the autocorrelation of average daily visitors is highest at lag 7 (0.77), then lag 14 (0.69). Because the horizon is 39 days, lag 7 alone is only known for the first week of the forecast.

![Daily series](reports/figures/daily_series.png)

![Autocorrelation](reports/figures/autocorr_daily.png)

## Repository layout
```text
src/forecast/   data loading, validation, metrics, baselines, linear models, backtesting, analysis
tests/          unit tests
notebooks/      EDA, modelling and backtest experiments
reports/        problem framing, data dictionary, feature ideas, figures
data/raw/       Kaggle files (not committed)
```

## Getting started
```bash
Requires Python 3.12 or newer
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -e ".[dev,notebooks]"
python -m pytest
```
Download the Kaggle files into `data/raw/`.

## Results so far
Validation window: the last 39 days of the training data (2017-03-15 to 2017-04-22). Lower RMSLE is better.

| Model | RMSLE |
|---|---|
| Naive (last value) | 0.838 |
| Global median | 0.833 |
| Seasonal naive (last same weekday) | 0.676 |
| Store median | 0.624 |
| Store log-mean | 0.622 |
| Mean of the last 4 same weekdays | 0.573 |
| Store x weekday log-mean | 0.551 |
| Linear (store + weekday + holiday) | 0.599 |
| Linear with store x weekday and holiday flag | 0.546 |

The linear model with a store x weekday term is slightly better than the strongest baseline (RMSLE 0.546 against 0.551, a gain of about 0.8%; 95% bootstrap interval 0.0031 to 0.0067 across the 39 validation dates). On an earlier 39-day window the gain is only about 0.001, so the two are close. The validation window contains one holiday date, the test period four.

## Backtest

Eight cutoffs, every 14 days from 2016-12-06 to 2017-03-14, each scored on the next 39 days. Neighbouring windows overlap by 25 days.

Golden Week is scored separately with cutoff 2016-04-22. It has only 113 days of history and 314 stores, so it is not part of the 8-window mean.

| Model | 8-window mean | Windows better than baseline | Golden Week 2016 |
|---|---:|---:|---:|
| Linear with store x weekday | 0.5558 | 8 of 8 | 0.5726 |
| Store x weekday log-mean (baseline) | 0.5595 | reference | 0.5808 |
| Linear (store + weekday + holiday) | 0.5971 | 0 of 8 | 0.6070 |
| Mean of the last 4 same weekdays | 0.6010 | 0 of 8 | 0.6083 |
| Store median | 0.6255 | 0 of 8 | 0.6342 |

Linear B achieved the best Golden Week RMSLE (0.5726), slightly outperforming the store x weekday log-mean baseline (0.5808).

## Status and next steps
Done: data loader with tests, exploratory analysis, time-based validation, baseline forecasts, linear models with interactions, error analysis and model comparison with bootstrap intervals.

Next:
- Feature pipeline (days around Golden Week, store history, reservations known at the cutoff)
- Gradient boosting with tuning and error analysis
- API, container and monitoring