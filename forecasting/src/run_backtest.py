"""
Single-command reproducible backtest runner for BikeCast.
Executes:
1. Expanding-window rolling-origin backtest across Q4 2025 (Oct, Nov, Dec 2025 folds)
2. Final out-of-time evaluation on Jan 2026 hold-out data
3. Exports metrics tables (including Raw vs. Conformal CQR intervals) and 3 figures to forecasting/results/
"""

from pathlib import Path
import sys
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import (
    compute_metrics,
    compute_quantile_metrics,
    evaluate_by_regime,
    evaluate_by_site,
    plot_error_by_site,
    plot_forecast_vs_actual,
    plot_quantile_coverage,
)
from features import build_features, load_raw_model_tables
from models import (
    fit_predict_conformal_quantiles,
    fit_predict_ets_per_site,
    fit_predict_gbdt,
    fit_predict_quantiles,
    fit_predict_ridge,
    predict_baselines,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

EXPANDING_FOLDS = [
    ("Fold1_Oct2025", "2025-09-30", "2025-10-01", "2025-10-31"),
    ("Fold2_Nov2025", "2025-10-31", "2025-11-01", "2025-11-30"),
    ("Fold3_Dec2025", "2025-11-30", "2025-12-01", "2025-12-31"),
    ("Holdout_Jan2026", "2025-12-31", "2026-01-01", "2026-01-31"),
]

POINT_MODELS = [
    "Naive_LastWeek",
    "MovingAvg_7d",
    "Ridge_CalendarWeather",
    "ETS_PerSite",
    "GBDT_Global",
    "Quantile_q50",
]


def run_all() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_model_tables()

    fold_predictions = []
    fold_metric_rows = []

    for fold_name, train_end, test_start, test_end in EXPANDING_FOLDS:
        feat_df = build_features(raw_df, train_end=train_end)

        train_df = feat_df.loc[feat_df["date"] <= pd.Timestamp(train_end)].copy()
        test_df = feat_df.loc[
            (feat_df["date"] >= pd.Timestamp(test_start)) & (feat_df["date"] <= pd.Timestamp(test_end))
        ].copy()

        print(f"[{fold_name}] Train rows: {len(train_df):,} | Test rows: {len(test_df):,}")

        preds = test_df[
            ["site_id", "site_name", "city", "date", "bikes_total", "is_weekend", "is_holiday", "is_rainy"]
        ].copy()
        preds["fold"] = fold_name

        # 1. Baselines
        baselines = predict_baselines(test_df)
        for b_name, b_vals in baselines.items():
            preds[b_name] = b_vals

        # 2. Ridge (Calendar + Weather)
        preds["Ridge_CalendarWeather"] = fit_predict_ridge(train_df, test_df)

        # 3. Classical per-site ETS
        preds["ETS_PerSite"] = fit_predict_ets_per_site(train_df, test_df)

        # 4. Global Gradient Boosting
        preds["GBDT_Global"] = fit_predict_gbdt(train_df, test_df)

        # 5. Raw Quantile Gradient Boosting (10%, 50%, 90%)
        q_preds = fit_predict_quantiles(train_df, test_df)
        preds["q10"] = q_preds["q10"]
        preds["Quantile_q50"] = q_preds["q50"]
        preds["q90"] = q_preds["q90"]

        # 6. Conformalized Quantile Regression (CQR, 30-day chronological calibration)
        cqr_preds = fit_predict_conformal_quantiles(train_df, test_df, cal_days=30, alpha=0.20)
        preds["cqr_q10"] = cqr_preds["cqr_q10"]
        preds["cqr_q50"] = cqr_preds["cqr_q50"]
        preds["cqr_q90"] = cqr_preds["cqr_q90"]

        fold_predictions.append(preds)

        y_true = preds["bikes_total"].to_numpy()
        for m in POINT_MODELS:
            m_scores = compute_metrics(y_true, preds[m].to_numpy())
            fold_metric_rows.append({"split": fold_name, "model": m, **m_scores})

    all_preds = pd.concat(fold_predictions, ignore_index=True)

    rolling_df = all_preds.loc[all_preds["fold"] != "Holdout_Jan2026"]
    holdout_df = all_preds.loc[all_preds["fold"] == "Holdout_Jan2026"]

    summary_rows = []
    for split_label, sub_df in [("Rolling_Q4_2025", rolling_df), ("Holdout_Jan2026", holdout_df)]:
        y_true = sub_df["bikes_total"].to_numpy()
        naive_mae = compute_metrics(y_true, sub_df["Naive_LastWeek"].to_numpy())["MAE"]

        for m in POINT_MODELS:
            scores = compute_metrics(y_true, sub_df[m].to_numpy())
            mae_reduction_pct = round(100.0 * (naive_mae - scores["MAE"]) / naive_mae, 2)
            summary_rows.append(
                {
                    "evaluation_window": split_label,
                    "model": m,
                    **scores,
                    "MAE_Reduction_vs_Naive_pct": mae_reduction_pct,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    fold_detail_df = pd.DataFrame(fold_metric_rows)

    # Quantile interval calibration summary (Raw vs. Conformalized CQR)
    q_rows = []
    for split_label, sub_df in [
        ("Rolling_Q4_2025", rolling_df),
        ("Holdout_Jan2026", holdout_df),
        ("All_Eval_Oct25_Jan26", all_preds),
    ]:
        y_eval = sub_df["bikes_total"].to_numpy()
        raw_q = compute_quantile_metrics(
            y_eval,
            sub_df["q10"].to_numpy(),
            sub_df["Quantile_q50"].to_numpy(),
            sub_df["q90"].to_numpy(),
        )
        q_rows.append({"evaluation_window": split_label, "method": "Raw_Quantile_GBDT", **raw_q})

        cqr_q = compute_quantile_metrics(
            y_eval,
            sub_df["cqr_q10"].to_numpy(),
            sub_df["cqr_q50"].to_numpy(),
            sub_df["cqr_q90"].to_numpy(),
        )
        q_rows.append({"evaluation_window": split_label, "method": "Conformal_CQR_GBDT", **cqr_q})
    quantile_df = pd.DataFrame(q_rows)

    site_df = evaluate_by_site(all_preds, ["Naive_LastWeek", "Ridge_CalendarWeather", "ETS_PerSite", "GBDT_Global"])
    regime_df = evaluate_by_regime(all_preds, ["Naive_LastWeek", "Ridge_CalendarWeather", "ETS_PerSite", "GBDT_Global"])

    summary_df.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)
    fold_detail_df.to_csv(RESULTS_DIR / "metrics_by_fold.csv", index=False)
    quantile_df.to_csv(RESULTS_DIR / "quantile_calibration.csv", index=False)
    site_df.to_csv(RESULTS_DIR / "metrics_by_site.csv", index=False)
    regime_df.to_csv(RESULTS_DIR / "metrics_by_regime.csv", index=False)

    busiest_label = plot_forecast_vs_actual(all_preds, RESULTS_DIR / "fig1_forecast_vs_actual.png")
    plot_error_by_site(site_df, RESULTS_DIR / "fig2_error_by_site.png")
    plot_quantile_coverage(all_preds, RESULTS_DIR / "fig3_quantile_coverage.png")

    print("\n=== SUMMARY METRICS (with known weather) ===")
    print(summary_df.to_string(index=False))
    print("\n=== QUANTILE INTERVAL CALIBRATION (Target 80%) ===")
    print(quantile_df.to_string(index=False))
    print(f"\nBusiest counter plotted in fig1: {busiest_label}")
    print(f"All outputs written to: {RESULTS_DIR}")


if __name__ == "__main__":
    run_all()