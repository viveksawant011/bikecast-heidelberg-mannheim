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
|                   | ETS_PerSite           | 1–31 days      |     430.92 |     833.07 |     22.35 % |       -0.42 % |
|                   | **GBDT_Global**       | 1 day          | **254.13** | **546.05** | **13.18 %** |  **+40.78 %** |
|                   | Quantile_q50          | 1 day          |     258.31 |     541.47 |     13.40 % |      +39.81 % |
| Hold-out Jan 2026 | Naive_LastWeek        | 1 day          |     416.00 |     867.81 |     28.70 % |           n/a |
|                   | MovingAvg_7d          | 1 day          |     435.12 |     824.12 |     30.02 % |       -4.60 % |
|                   | Ridge_CalendarWeather | none (no lags) |     487.58 |     980.21 |     33.64 % |      -17.21 % |
|                   | ETS_PerSite           | 1–31 days      |     982.30 |    1687.84 |     67.77 % |     -136.13 % |
|                   | **GBDT_Global**       | 1 day          | **225.46** | **384.72** | **15.56 %** |  **+45.80 %** |
|                   | Quantile_q50          | 1 day          |     257.55 |     583.69 |     17.77 % |      +38.09 % |

**Reading the table**

- GBDT and the naive baseline are directly comparable (both 1 day ahead). GBDT reduces MAE by about 41 % (Q4) and 46 % (Jan 2026).
- ETS forecasts the whole test month from the end of training, so it has a much longer horizon than the lag-based models. Its weak January result mainly reflects this, and it should not be read as a like-for-like comparison.
- Ridge has no lag features, so it cannot react to recent changes. This is a design choice of the baseline, not a limit of linear models.

### Prediction intervals (q10–q90, nominal 80 %)

| Window                  | Method                 | Empirical coverage | Mean width (bikes/day) | Pinball loss |
| ----------------------- | ---------------------- | -----------------: | ---------------------: | -----------: |
| Q4 2025 (Oct–Dec)       | Raw_Quantile_GBDT      |            60.05 % |                 545.93 |        92.31 |
|                         | **Conformal_CQR_GBDT** |        **78.47 %** |             **763.54** |   **104.90** |
| Hold-out Jan 2026       | Raw_Quantile_GBDT      |            69.20 % |                 558.64 |        78.66 |
|                         | **Conformal_CQR_GBDT** |        **89.89 %** |             **796.17** |    **72.42** |
| All (Oct 2025–Jan 2026) | Raw_Quantile_GBDT      |            62.34 % |                 549.11 |        88.89 |
|                         | **Conformal_CQR_GBDT** |        **81.33 %** |             **771.71** |    **96.77** |

Raw quantile intervals under-cover at **62.34 %** (nominal 80 %). Applying **Conformalized Quantile Regression (CQR)** using a 30-day chronological calibration hold-out at the end of each training fold brings overall coverage to **81.33 %** (78.47 % in Q4 2025 and 89.89 % on the Jan 2026 hold-out).

## 4. Figures

![Forecast vs actual](results/fig1_forecast_vs_actual.png)
![Error by site](results/fig2_error_by_site.png)
![Quantile coverage](results/fig3_quantile_coverage.png)

## 5. Limitations and next steps

1. **One year of data.** Models cannot learn annual seasonality. Temperature and recent lags act as proxies. A second year of MobiData BW history is the main next step.
2. **Observed weather.** A real deployment would use weather forecasts (e.g. DWD MOSMIX), adding forecast error, especially for rain timing.
3. **Global conformal margin.** CQR applies a single additive margin across all 29 stations; adaptive/localized conformal calibration per station or day regime is a natural next step to tighten interval widths on low-volume stations.
4. **Horizon mismatch** between ETS and the lag-based models (see Section 3). Next step: refit ETS with each day's actuals and add a Ridge variant with lag features.
5. **No hyperparameter tuning** and no multi-step (more than 1 day ahead) evaluation for the GBDT models.
