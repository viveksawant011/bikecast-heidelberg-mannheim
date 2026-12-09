# BikeCast: Daily Bicycle Traffic Forecasting (Heidelberg & Mannheim)

**Individual extension by Vivek Sawant**, built on the Group 07 FAIR data product ([DOI: 10.5281/zenodo.24058367](https://doi.org/10.5281/zenodo.24058367)). The group's cleaning pipeline and data are unchanged; everything in `forecasting/` is my own work.

## 1. Objective

The group analysis showed that weather and calendar effects explain about 57 % of historical variance in bike counts. BikeCast turns this into **next-day forecasts per counting station**, with prediction intervals, for 29 Eco-Counter stations. It compares simple baselines, a linear model, classical exponential smoothing and gradient boosting.

## 2. Data and evaluation protocol

- **Input:** `data/processed/2025/model_table.csv` and `data/processed/2026-01/model_table.csv`.
- **Filtering:** station `B38. RI. AUS` is excluded (documented Sept 2025 direction-swap level shift), which leaves 29 stations. Outage and missing days have no target value and are not evaluated. As a side effect, days whose `lag_1` or `lag_7` falls on an outage are also dropped.
- **Features (`src/features.py`):**
  - Calendar: weekday, weekend, Baden-Württemberg public holiday, month.
  - Weather (observed DWD values): temperature (mean/min/max), precipitation, rain flag, sunshine, wind, humidity.
  - Past-only history: `lag_1`, `lag_7`, 7-day rolling mean (shifted by one day), and a per-station mean level (`site_scale`) fitted on the training period of each fold only.
- **Backtest:** expanding window, four folds. Training always ends before the test month.

| Fold     | Train        | Test     |
| -------- | ------------ | -------- |
| 1        | Jan–Sep 2025 | Oct 2025 |
| 2        | Jan–Oct 2025 | Nov 2025 |
| 3        | Jan–Nov 2025 | Dec 2025 |
| Hold-out | Jan–Dec 2025 | Jan 2026 |

No hyperparameters were tuned (fixed defaults), so no fold was used for model selection.

- **Metrics:** MAE, RMSE and WAPE (pooled over all station-days). MAPE is avoided because of near-zero counts.

## 3. Results

All results use **observed weather** ("known weather") and are 1-day-ahead where lags are used. See the horizon column.

| Window            | Model                 | Horizon        |        MAE |       RMSE |        WAPE | MAE vs. Naive |
| ----------------- | --------------------- | -------------- | ---------: | ---------: | ----------: | ------------: |
| Q4 2025 (Oct–Dec) | Naive_LastWeek        | 1 day          |     429.13 |     903.61 |     22.26 % |           n/a |
|                   | MovingAvg_7d          | 1 day          |     583.57 |    1035.59 |     30.27 % |      -35.99 % |
|                   | Ridge_CalendarWeather | none (no lags) |     565.30 |    1032.20 |     29.32 % |      -31.73 % |
|                   | ETS_PerSite           | 1–31 days      |     431.11 |     833.33 |     22.36 % |       -0.46 % |
|                   | **GBDT_Global**       | 1 day          | **256.80** | **544.42** | **13.32 %** |  **+40.16 %** |
|                   | Quantile_q50          | 1 day          |     257.74 |     546.29 |     13.37 % |      +39.94 % |
| Hold-out Jan 2026 | Naive_LastWeek        | 1 day          |     416.00 |     867.81 |     28.70 % |           n/a |
|                   | MovingAvg_7d          | 1 day          |     435.12 |     824.12 |     30.02 % |       -4.60 % |
|                   | Ridge_CalendarWeather | none (no lags) |     487.58 |     980.21 |     33.64 % |      -17.21 % |
|                   | ETS_PerSite           | 1–31 days      |     981.91 |    1687.42 |     67.75 % |     -136.04 % |
|                   | **GBDT_Global**       | 1 day          | **226.42** | **391.28** | **15.62 %** |  **+45.57 %** |
|                   | Quantile_q50          | 1 day          |     246.20 |     539.01 |     16.99 % |      +40.82 % |

**Reading the table**

- GBDT and the naive baseline are directly comparable (both 1 day ahead). GBDT reduces MAE by about 40 % (Q4) and 46 % (Jan 2026).
- ETS forecasts the whole test month from the end of training, so it has a much longer horizon than the lag-based models. Its weak January result mainly reflects this, and it should not be read as a like-for-like comparison.
- Ridge has no lag features, so it cannot react to recent changes. This is a design choice of the baseline, not a limit of linear models.

### Prediction intervals (q10–q90, nominal 80 %)

| Window                  | Empirical coverage | Mean width (bikes/day) | Pinball loss |
| ----------------------- | -----------------: | ---------------------: | -----------: |
| Q4 2025                 |            60.59 % |                 546.76 |        91.77 |
| Hold-out Jan 2026       |            67.01 % |                 548.78 |        77.12 |
| All (Oct 2025–Jan 2026) |            62.20 % |                 547.27 |        88.10 |

The intervals are **not calibrated**: they cover about 62 % of actual values instead of 80 %.

## 4. Figures

![Forecast vs actual](results/fig1_forecast_vs_actual.png)
![Error by site](results/fig2_error_by_site.png)
![Quantile coverage](results/fig3_quantile_coverage.png)

## 5. Limitations and next steps

1. **One year of data.** Models cannot learn annual seasonality. Temperature and recent lags act as proxies. A second year of MobiData BW history is the main next step.
2. **Observed weather.** A real deployment would use weather forecasts (e.g. DWD MOSMIX), adding forecast error, especially for rain timing.
3. **Interval undercoverage** of 13–20 percentage points. Conformal calibration is the planned fix.
4. **Horizon mismatch** between ETS and the lag-based models (see Section 3). Next step: refit ETS with each day's actuals and add a Ridge variant with lag features.
5. **No hyperparameter tuning** and no multi-step (more than 1 day ahead) evaluation for the GBDT models.

## 6. Reproduce

```bash
pip install -r requirements.txt
python -m pytest -v
python forecasting/src/run_backtest.py   # about 15 s, rewrites forecasting/results/
```

Tests include leakage checks: changing the target on or after day _t_ must not change any lag feature on day _t_, and `site_scale` must depend only on the training period.
