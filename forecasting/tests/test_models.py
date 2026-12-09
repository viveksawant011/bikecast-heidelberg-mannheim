"""End-to-end smoke tests for BikeCast models, CQR intervals, and evaluation metrics."""

import sys
from pathlib import Path
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
for p in (str(SRC_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluate import compute_metrics, compute_quantile_metrics
from features import build_features
from models import (
    fit_predict_conformal_quantiles,
    fit_predict_ets_per_site,
    fit_predict_gbdt,
    fit_predict_quantiles,
    fit_predict_ridge,
    predict_baselines,
)
from test_features import _make_synthetic_df


def test_all_models_cqr_and_metrics_end_to_end():
    df = build_features(_make_synthetic_df(), train_end="2025-01-15")
    train_df = df[df["date"] <= "2025-01-15"].copy()
    test_df = df[df["date"] > "2025-01-15"].copy()
    y_true = test_df["bikes_total"].to_numpy()

    baselines = predict_baselines(test_df)
    ridge_preds = fit_predict_ridge(train_df, test_df)
    ets_preds = fit_predict_ets_per_site(train_df, test_df)
    gbdt_preds = fit_predict_gbdt(train_df, test_df)
    q_preds = fit_predict_quantiles(train_df, test_df)
    cqr_preds = fit_predict_conformal_quantiles(train_df, test_df, cal_days=4, alpha=0.20)

    for preds in [baselines["Naive_LastWeek"], baselines["MovingAvg_7d"], ridge_preds, ets_preds, gbdt_preds]:
        assert len(preds) == len(test_df)
        assert np.all(np.isfinite(preds))
        assert np.all(preds >= 0.0)

    assert np.all(q_preds["q10"] <= q_preds["q50"])
    assert np.all(q_preds["q50"] <= q_preds["q90"])
    assert np.all(cqr_preds["cqr_q10"] <= cqr_preds["cqr_q50"])
    assert np.all(cqr_preds["cqr_q50"] <= cqr_preds["cqr_q90"])

    m = compute_metrics(y_true, gbdt_preds)
    assert set(m.keys()) == {"MAE", "RMSE", "WAPE_pct"}

    qm = compute_quantile_metrics(y_true, cqr_preds["cqr_q10"], cqr_preds["cqr_q50"], cqr_preds["cqr_q90"])
    assert 0.0 <= qm["Coverage_80_pct"] <= 100.0