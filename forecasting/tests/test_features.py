"""
Unit tests for BikeCast feature engineering — specifically verifying zero target leakage.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Allow importing from forecasting/src
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import build_features, load_raw_model_tables, split_dataset


def _make_synthetic_df() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=20, freq="D")
    rows = []
    for site_id, site_name, base in [(101, "Plöck", 1000.0), (102, "Neckarbrücke", 2000.0)]:
        for i, d in enumerate(dates):
            rows.append(
                {
                    "site_id": site_id,
                    "site_name": site_name,
                    "city": "Heidelberg",
                    "date": d,
                    "bikes_total": base + i * 10.0,
                    "is_missing": False,
                    "is_outage": False,
                    "is_zero": False,
                    "is_outlier": False,
                    "temp_mean_c": 10.0,
                    "temp_max_c": 14.0,
                    "temp_min_c": 5.0,
                    "precip_mm": 0.0,
                    "sunshine_h": 5.0,
                    "wind_mean_ms": 3.0,
                    "humidity_pct": 70.0,
                    "is_rainy": False,
                    "weekday": d.day_name(),
                    "is_weekend": d.dayofweek >= 5,
                    "is_holiday": False,
                    "month": d.month,
                }
            )
    return pd.DataFrame(rows)


def test_no_lag_leakage_from_current_or_future_days():
    """Altering bikes_total on day t or > t must not change any lag feature on day t."""
    df_orig = _make_synthetic_df()
    feat_orig = build_features(df_orig, train_end="2025-01-15")

    target_date = pd.Timestamp("2025-01-12")

    # Perturb bikes_total on target_date and all subsequent dates
    df_perturbed = df_orig.copy()
    mask_future = (df_perturbed["site_id"] == 101) & (df_perturbed["date"] >= target_date)
    df_perturbed.loc[mask_future, "bikes_total"] = 999_999.0

    feat_perturbed = build_features(df_perturbed, train_end="2025-01-15")

    row_orig = feat_orig[(feat_orig["site_id"] == 101) & (feat_orig["date"] == target_date)].iloc[0]
    row_pert = feat_perturbed[(feat_perturbed["site_id"] == 101) & (feat_perturbed["date"] == target_date)].iloc[0]

    assert row_orig["lag_1"] == row_pert["lag_1"]
    assert row_orig["lag_7"] == row_pert["lag_7"]
    assert np.isclose(row_orig["rolling_mean_7"], row_pert["rolling_mean_7"])


def test_site_scale_uses_training_window_only():
    """site_scale must depend only on dates <= train_end."""
    df_orig = _make_synthetic_df()
    feat_orig = build_features(df_orig, train_end="2025-01-15")

    df_perturbed = df_orig.copy()
    df_perturbed.loc[df_perturbed["date"] > "2025-01-15", "bikes_total"] = 500_000.0
    feat_perturbed = build_features(df_perturbed, train_end="2025-01-15")

    assert np.allclose(feat_orig["site_scale"], feat_perturbed["site_scale"])


def test_real_data_filtering_and_splits():
    """Verify B38. RI. AUS and outages are excluded and chronological splits do not overlap."""
    raw = load_raw_model_tables()
    assert not raw["site_name"].str.contains("B38. RI. AUS", case=False).any()

    feat = build_features(raw)
    assert not feat["is_outage"].any()
    assert not feat["is_missing"].any()
    assert feat["site_id"].nunique() == 29

    splits = split_dataset(feat)
    assert splits["train"]["date"].max() < splits["val"]["date"].min()
    assert splits["val"]["date"].max() < splits["test_2025"]["date"].min()
    assert splits["test_2025"]["date"].max() < splits["holdout_26"]["date"].min()
    assert len(splits["holdout_26"]) > 0