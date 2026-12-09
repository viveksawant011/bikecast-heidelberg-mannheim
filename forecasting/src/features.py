"""
Feature engineering for BikeCast.
All lag and rolling features are computed strictly from past observations (< t),
and site-level scaling statistics are fit exclusively on the training split.
"""

from pathlib import Path
import numpy as np
import pandas as pd

EXCLUDED_SITE_SUBSTRING = "B38. RI. AUS"

WEEKDAY_MAP = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

FEATURE_COLS = [
    "site_id",
    "weekday_num",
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
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "site_scale",
]

TARGET_COL = "bikes_total"


def load_raw_model_tables(
    path_2025: str | Path = "data/processed/2025/model_table.csv",
    path_2026: str | Path = "data/processed/2026-01/model_table.csv",
) -> pd.DataFrame:
    """Load 2025 and Jan 2026 model tables, drop the B38. RI. AUS level-shift site, and sort."""
    df_25 = pd.read_csv(path_2025)
    df_26 = pd.read_csv(path_2026)
    df = pd.concat([df_25, df_26], ignore_index=True)

    df["date"] = pd.to_datetime(df["date"])

    # Drop B38. RI. AUS counter due to documented Sept 2025 direction-swap level shift
    mask_excluded = df["site_name"].astype(str).str.contains(
        EXCLUDED_SITE_SUBSTRING, case=False, na=False
    )
    df = df.loc[~mask_excluded].copy()

    # Ensure boolean flags are proper booleans
    for flag in ["is_missing", "is_outage", "is_zero", "is_outlier", "is_rainy", "is_weekend", "is_holiday"]:
        if flag in df.columns:
            df[flag] = df[flag].astype(bool)

    df = df.sort_values(["site_id", "date"]).reset_index(drop=True)
    return df


def build_features(
    df: pd.DataFrame,
    train_end: str = "2025-09-30",
) -> pd.DataFrame:
    """
    Compute calendar encodings, leak-free per-site lags, and train-only site scale factors.

    Steps:
    1. Compute lag_1, lag_7, and rolling_mean_7 on the contiguous daily series per site
       so calendar shifts align to exact days (t-1, t-7).
    2. Filter out rows where target bikes_total is missing or marked is_outage / is_missing.
    3. Compute site_scale strictly from rows <= train_end to prevent target leakage.
    """
    out = df.sort_values(["site_id", "date"]).copy()

    # Calendar numeric encoding
    if "weekday_num" not in out.columns:
        out["weekday_num"] = out["weekday"].map(WEEKDAY_MAP)
        # Fallback if any unexpected string exists
        out["weekday_num"] = out["weekday_num"].fillna(out["date"].dt.dayofweek).astype(int)

    for bcol in ["is_weekend", "is_holiday", "is_rainy"]:
        out[bcol] = out[bcol].astype(int)

    # Strict past-only lags grouped by site_id (on contiguous daily dates)
    grouped = out.groupby("site_id", group_keys=False)[TARGET_COL]
    out["lag_1"] = grouped.shift(1)
    out["lag_7"] = grouped.shift(7)
    out["rolling_mean_7"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=1).mean()
    )

    # Drop rows with invalid/outage target values AFTER date-aligned lag calculation
    valid_mask = (~out["is_outage"]) & (~out["is_missing"]) & (out[TARGET_COL].notna())
    out = out.loc[valid_mask].copy()

    # Drop initial rows per site where lag_7 is still NaN (first 7 days of Jan 2025)
    out = out.dropna(subset=["lag_1", "lag_7", "rolling_mean_7"]).copy()

    # Site-level scale factor computed ONLY on training dates
    train_cutoff = pd.to_datetime(train_end)
    train_subset = out.loc[out["date"] <= train_cutoff]
    site_means = train_subset.groupby("site_id")[TARGET_COL].mean()
    global_train_mean = float(train_subset[TARGET_COL].mean())

    out["site_scale"] = out["site_id"].map(site_means).fillna(global_train_mean)

    # Fill rare missing weather sensor values (e.g., wind/humidity) using train medians
    weather_num_cols = [
        "temp_mean_c",
        "temp_max_c",
        "temp_min_c",
        "precip_mm",
        "sunshine_h",
        "wind_mean_ms",
        "humidity_pct",
    ]
    for col in weather_num_cols:
        if out[col].isna().any():
            med = out.loc[out["date"] <= train_cutoff, col].median()
            out[col] = out[col].fillna(med)

    return out.sort_values(["site_id", "date"]).reset_index(drop=True)


def split_dataset(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Split engineered dataset into chronological evaluation windows:
    - train:      Jan–Sep 2025 (2025-01-01 to 2025-09-30)
    - val:        Oct 2025     (2025-10-01 to 2025-10-31)
    - test_2025:  Nov–Dec 2025 (2025-11-01 to 2025-12-31)
    - holdout_26: Jan 2026     (2026-01-01 to 2026-01-31)
    """
    splits = {
        "train": df.loc[(df["date"] >= "2025-01-01") & (df["date"] <= "2025-09-30")].copy(),
        "val": df.loc[(df["date"] >= "2025-10-01") & (df["date"] <= "2025-10-31")].copy(),
        "test_2025": df.loc[(df["date"] >= "2025-11-01") & (df["date"] <= "2025-12-31")].copy(),
        "holdout_26": df.loc[(df["date"] >= "2026-01-01") & (df["date"] <= "2026-01-31")].copy(),
    }
    return splits