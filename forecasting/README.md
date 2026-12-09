# BikeCast — Daily Bicycle Traffic Forecasting (Heidelberg & Mannheim)

**Individual Extension by Vivek Sawant**, built on the Group 07 FAIR data product ([DOI: 10.5281/zenodo.24058367](https://doi.org/10.5281/zenodo.24058367)).

---

## 1. Problem & Objective

While the group data product quantified how weather and calendar factors explain historical bicycle traffic variance ($R^2 \approx 0.57$), municipal mobility teams need **next-day operational forecasts** per counting station—along with calibrated uncertainty bounds—to plan winter maintenance, bike lane operations, and event management.

**BikeCast** frames daily bicycle count prediction across **29 Eco-Counter stations** in Heidelberg and Mannheim as a multi-site supervised time-series forecasting problem, benchmarked against naive seasonal baselines and classical per-site exponential smoothing.

---

## 2. Data & Chronological Evaluation Protocol

- **Inputs:** `data/processed/2025/model_table.csv` and `data/processed/2026-01/model_table.csv`.
- **Filtering:** Excluded sensor outages (`is_outage`), imputed missing dates (`is_missing`), and the `B38. RI. AUS` station (documented September 2025 direction-swap level shift), leaving **29 active counter sites**.
- **Leak-Free Feature Engineering (`src/features.py`):**
  - **Calendar:** Weekday encoding, weekend flag, Baden-Württemberg public holiday flag, month.
  - **Weather (known weather):** Daily mean/min/max temperature, precipitation (mm), rain flag ($\ge 1.0\text{ mm}$), sunshine duration, mean wind speed, relative humidity (DWD station 05906 Mannheim).
  - **Past-Only Lags & Scaling:** 1-day lag (`lag_1`), same-weekday 7-day lag (`lag_7`), trailing 7-day rolling mean (`rolling_mean_7` shifted by 1 day), and a per-site mean volume scale factor (`site_scale`) fit **strictly on the training cutoff** of each fold.
- **Expanding-Window Backtest + Out-of-Time Hold-Out:**
  - **Fold 1 (Validation):** Train `Jan–Sep 2025` $\rightarrow$ Evaluate `Oct 2025`
  - **Fold 2 (Test):** Train `Jan–Oct 2025` $\rightarrow$ Evaluate `Nov 2025`
  - **Fold 3 (Test):** Train `Jan–Nov 2025` $\rightarrow$ Evaluate `Dec 2025`
  - **Final Hold-Out:** Train `Jan–Dec 2025` $\rightarrow$ Evaluate `Jan 2026`

---

## 3. Results _(Evaluated with Known Weather)_

> **Note:** All weather covariates use realized DWD daily observations ("with known weather"). See [Section 5](#5-honest-limitations--next-steps) for operational implications.

### Point Forecast Comparison

| Evaluation Window               | Model                          | MAE (bikes/day) |       RMSE |   WAPE (%) | MAE vs. Naive Last Week |
| :------------------------------ | :----------------------------- | --------------: | ---------: | ---------: | ----------------------: |
| **Rolling Q4 2025** _(Oct–Dec)_ | `Naive_LastWeek` _(Baseline)_  |          429.13 |     903.61 |     22.26% |                       — |
| **Rolling Q4 2025** _(Oct–Dec)_ | `MovingAvg_7d` _(Baseline)_    |          583.57 |   1,035.59 |     30.27% |                 -35.99% |
| **Rolling Q4 2025** _(Oct–Dec)_ | `Ridge_CalendarWeather`        |          565.30 |   1,032.20 |     29.32% |                 -31.73% |
| **Rolling Q4 2025** _(Oct–Dec)_ | `ETS_PerSite` _(Holt-Winters)_ |          430.92 |     833.07 |     22.35% |                  -0.42% |
| **Rolling Q4 2025** _(Oct–Dec)_ | **`GBDT_Global`**              |      **254.13** | **546.05** | **13.18%** |             **+40.78%** |
| **Rolling Q4 2025** _(Oct–Dec)_ | `Quantile_q50` _(Median GBDT)_ |          258.31 |     541.47 |     13.40% |                 +39.81% |
| **Hold-Out Jan 2026**           | `Naive_LastWeek` _(Baseline)_  |          416.00 |     867.81 |     28.70% |                       — |
| **Hold-Out Jan 2026**           | `MovingAvg_7d` _(Baseline)_    |          435.12 |     824.12 |     30.02% |                  -4.60% |
| **Hold-Out Jan 2026**           | `Ridge_CalendarWeather`        |          487.58 |     980.21 |     33.64% |                 -17.21% |
| **Hold-Out Jan 2026**           | `ETS_PerSite` _(Holt-Winters)_ |          982.30 |   1,687.84 |     67.77% |                -136.13% |
| **Hold-Out Jan 2026**           | **`GBDT_Global`**              |      **225.46** | **384.72** | **15.56%** |             **+45.80%** |
| **Hold-Out Jan 2026**           | `Quantile_q50` _(Median GBDT)_ |          257.55 |     583.69 |     17.77% |                 +38.09% |

**Key Takeaways:**

- **Cross-Site Pooling + Lags Win:** `GBDT_Global` reduces MAE by **40.8%** in Q4 2025 and **45.8%** on the unseen Jan 2026 hold-out compared to same-weekday seasonal naive forecasting.
- **Why Pure Calendar/Weather & Per-Site ETS Struggle in Winter:** `Ridge_CalendarWeather` lacks short-term autoregressive state, while univariate `ETS_PerSite` cannot see sudden winter cold/rain snaps and suffers trend drift over multi-week horizons.

### Probabilistic Quantile Intervals (`q10`–`q90`, Nominal Target = 80%)

| Evaluation Window                  | Empirical 80% Coverage | Mean Interval Width (bikes/day) | Mean Pinball Loss |
| :--------------------------------- | ---------------------: | ------------------------------: | ----------------: |
| **Rolling Q4 2025**                |                 60.05% |                          545.93 |             92.31 |
| **Hold-Out Jan 2026**              |                 69.20% |                          558.64 |             78.66 |
| **Combined (Oct 2025 – Jan 2026)** |             **62.34%** |                      **549.11** |         **88.89** |

---

## 4. Visual Diagnostics

### Busiest Station Forecast & 80% Prediction Interval (`Ernst-Walz-Brücke Querschnitt`, Heidelberg)

![Forecast vs Actual](results/fig1_forecast_vs_actual.png)

### Error Comparison Across All 29 Counter Sites (WAPE %)

![Error by Site](results/fig2_error_by_site.png)

### Empirical 80% Interval Coverage by Station and Regime

![Quantile Coverage](results/fig3_quantile_coverage.png)

---

## 5. Honest Limitations & Next Steps

1. **Single-Year Training Horizon (No Multi-Year Seasonality):** Because the dataset spans one full calendar year (2025) plus January 2026, models cannot observe recurring annual cycles (e.g., university semester starts or year-over-year winter holiday dips). Temperature and recent 7-day lags act as proxies for seasonal demand; incorporating a second full year of MobiData BW history is the primary next step.
2. **Realized Weather Inputs ("With Known Weather"):** Experiments use observed DWD daily weather measurements rather than numerical weather prediction (NWP) forecasts. Production deployment would substitute DWD MOSMIX forecast bulletins, adding modest weather forecast uncertainty—especially for precipitation timing—and would benefit from conformal calibration to close the ~11–20 percentage point winter interval undercoverage gap.

---

## 6. How to Reproduce

From the repository root:

```bash
# Run leak-free feature tests + upstream data quality tests
python -m pytest -v

# Run the expanding-window backtest, Jan 2026 hold-out evaluation, and regenerate all CSVs & plots
python forecasting/src/run_backtest.py
```
