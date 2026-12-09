"""
Forecasting models for BikeCast:
1. Baselines: Same-weekday last week (lag_7) and 7-day moving average (rolling_mean_7)
2. Ridge regression on calendar + weather features (linear benchmark)
3. Global Gradient Boosting across all sites (LightGBM with HistGradientBoosting fallback)
4. Classical per-site Holt-Winters ETS (statsmodels)
5. Quantile Gradient Boosting (10%, 50%, 90%) + Conformalized Quantile Regression (CQR)
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from features import FEATURE_COLS, TARGET_COL

try:
    from lightgbm import LGBMRegressor

    HAS_LIGHTGBM = True
except (ImportError, OSError):
    HAS_LIGHTGBM = False


CALENDAR_WEATHER_CAT = ["site_id", "weekday_num"]
CALENDAR_WEATHER_NUM = [
    "is_weekend",
    "is_holiday",
    "is_rainy",
    "month",
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "precip_mm",
    "sunshine_h",
    "wind_mean_ms",
    "humidity_pct",
]


def predict_baselines(test_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return predictions for both naive baselines directly from past-only lag columns."""
    return {
        "Naive_LastWeek": np.clip(test_df["lag_7"].to_numpy(dtype=float), 0.0, None),
        "MovingAvg_7d": np.clip(test_df["rolling_mean_7"].to_numpy(dtype=float), 0.0, None),
    }


def fit_predict_ridge(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """
    Fit Ridge regression on calendar + weather features (plus site fixed effects).
    Represents the group's explanatory model converted into an out-of-sample forecaster.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CALENDAR_WEATHER_CAT),
            ("num", StandardScaler(), CALENDAR_WEATHER_NUM),
        ]
    )
    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("ridge", Ridge(alpha=10.0, random_state=42)),
        ]
    )
    cols = CALENDAR_WEATHER_CAT + CALENDAR_WEATHER_NUM
    model.fit(train_df[cols], train_df[TARGET_COL])
    preds = model.predict(test_df[cols])
    return np.clip(preds, 0.0, None)


def _make_gbdt(objective: str = "regression", alpha: float | None = None):
    """Instantiate LightGBM regressor if available, else scikit-learn HistGradientBoosting."""
    if HAS_LIGHTGBM:
        params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample_for_bin": 50000,
            "min_child_samples": 20,
            "random_state": 42,
            "deterministic": True,
            "n_jobs": 1,
            "verbose": -1,
        }
        if objective == "quantile" and alpha is not None:
            params["objective"] = "quantile"
            params["alpha"] = alpha
        else:
            params["objective"] = "regression"
        return LGBMRegressor(**params)

    if objective == "quantile" and alpha is not None:
        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=alpha,
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            categorical_features=["site_id"],
            random_state=42,
        )
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        categorical_features=["site_id"],
        random_state=42,
    )


def _prepare_gbdt_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURE_COLS].copy()
    X["site_id"] = X["site_id"].astype("category")
    return X


def fit_predict_gbdt(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Fit one global gradient boosted tree across all 29 counter sites."""
    model = _make_gbdt(objective="regression")
    X_train = _prepare_gbdt_X(train_df)
    X_test = _prepare_gbdt_X(test_df)
    model.fit(X_train, train_df[TARGET_COL])
    preds = model.predict(X_test)
    return np.clip(preds, 0.0, None)


def fit_predict_ets_per_site(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """
    Fit a classical Holt-Winters Exponential Smoothing (ETS) model with weekly seasonality
    (period=7) independently for each counter site and forecast across the test window.
    """
    preds_series = pd.Series(index=test_df.index, dtype=float)

    for site_id, test_site in test_df.groupby("site_id"):
        train_site = train_df.loc[train_df["site_id"] == site_id].sort_values("date")
        test_site_sorted = test_site.sort_values("date")

        if train_site.empty:
            preds_series.loc[test_site_sorted.index] = test_site_sorted["lag_7"].to_numpy()
            continue

        full_idx = pd.date_range(train_site["date"].min(), train_site["date"].max(), freq="D")
        y_train = (
            train_site.set_index("date")[TARGET_COL]
            .reindex(full_idx)
            .interpolate(method="linear")
            .bfill()
            .ffill()
        )

        max_test_date = test_site_sorted["date"].max()
        horizon = (max_test_date - full_idx[-1]).days
        if horizon <= 0:
            preds_series.loc[test_site_sorted.index] = test_site_sorted["lag_7"].to_numpy()
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if len(y_train) >= 21:
                    ets = ExponentialSmoothing(
                        y_train,
                        trend="add",
                        damped_trend=True,
                        seasonal="add",
                        seasonal_periods=7,
                        initialization_method="estimated",
                    ).fit(optimized=True)
                else:
                    ets = ExponentialSmoothing(
                        y_train,
                        trend="add",
                        damped_trend=True,
                        initialization_method="estimated",
                    ).fit(optimized=True)
                fc = ets.forecast(horizon)
            except Exception:
                last_7 = y_train.iloc[-7:].to_numpy()
                repeats = int(np.ceil(horizon / 7))
                fc_vals = np.tile(last_7, repeats)[:horizon]
                fc_idx = pd.date_range(full_idx[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
                fc = pd.Series(fc_vals, index=fc_idx)

        site_preds = fc.reindex(test_site_sorted["date"]).fillna(y_train.mean()).to_numpy()
        preds_series.loc[test_site_sorted.index] = np.clip(site_preds, 0.0, None)

    return preds_series.loc[test_df.index].to_numpy()


def fit_predict_quantiles(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90),
) -> dict[str, np.ndarray]:
    """
    Fit raw quantile gradient boosting models (10%, 50%, 90%) to produce median point forecasts
    and uncalibrated 80% prediction intervals [q10, q90].
    """
    X_train = _prepare_gbdt_X(train_df)
    X_test = _prepare_gbdt_X(test_df)

    raw_preds = []
    for q in quantiles:
        model = _make_gbdt(objective="quantile", alpha=q)
        model.fit(X_train, train_df[TARGET_COL])
        raw_preds.append(np.clip(model.predict(X_test), 0.0, None))

    # Enforce non-crossing quantiles (q10 <= q50 <= q90)
    stacked = np.sort(np.vstack(raw_preds), axis=0)
    return {
        "q10": stacked[0],
        "q50": stacked[1],
        "q90": stacked[2],
    }


def fit_predict_conformal_quantiles(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cal_days: int = 30,
    alpha: float = 0.20,
) -> dict[str, np.ndarray]:
    """
    Conformalized Quantile Regression (CQR, Romano et al. 2019):
    1. Hold out the final `cal_days` of `train_df` as a chronological calibration window.
    2. Fit quantile GBDT models (10%, 50%, 90%) on the proper training subset.
    3. Compute conformity scores E_i = max(q10_i - y_i, y_i - q90_i) on the calibration window.
    4. Adjust test intervals by the finite-sample (1 - alpha) empirical quantile of E_i.
    """
    max_train_date = train_df["date"].max()
    cal_start = max_train_date - pd.Timedelta(days=cal_days - 1)

    proper_train = train_df.loc[train_df["date"] < cal_start].copy()
    cal_df = train_df.loc[train_df["date"] >= cal_start].copy()

    if proper_train.empty or cal_df.empty:
        raw = fit_predict_quantiles(train_df, test_df)
        return {
            "cqr_q10": raw["q10"],
            "cqr_q50": raw["q50"],
            "cqr_q90": raw["q90"],
            "cqr_margin": np.array(0.0),
        }

    cal_preds = fit_predict_quantiles(proper_train, cal_df)
    test_preds = fit_predict_quantiles(proper_train, test_df)

    y_cal = cal_df[TARGET_COL].to_numpy(dtype=float)
    scores = np.maximum(cal_preds["q10"] - y_cal, y_cal - cal_preds["q90"])

    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    margin = float(np.quantile(scores, q_level, method="higher"))

    cqr_q10 = np.clip(test_preds["q10"] - margin, 0.0, None)
    cqr_q50 = np.clip(test_preds["q50"], 0.0, None)
    cqr_q90 = np.clip(test_preds["q90"] + margin, 0.0, None)

    stacked = np.sort(np.vstack([cqr_q10, cqr_q50, cqr_q90]), axis=0)
    return {
        "cqr_q10": stacked[0],
        "cqr_q50": stacked[1],
        "cqr_q90": stacked[2],
        "cqr_margin": np.array(margin),
    }