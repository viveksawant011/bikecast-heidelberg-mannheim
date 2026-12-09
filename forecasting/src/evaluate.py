"""
Evaluation metrics, regime breakdowns, and plotting utilities for BikeCast.
All artifacts are saved strictly inside forecasting/results/.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and WAPE (%) — avoiding MAPE due to zero-count days."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    abs_err = np.abs(y_true - y_pred)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(100.0 * np.sum(abs_err) / denom) if denom > 0 else np.nan

    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "WAPE_pct": round(wape, 2)}


def compute_quantile_metrics(
    y_true: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
) -> dict[str, float]:
    """Compute 80% prediction interval coverage (%), mean interval width, and average pinball loss."""
    y_true = np.asarray(y_true, dtype=float)
    q10 = np.asarray(q10, dtype=float)
    q50 = np.asarray(q50, dtype=float)
    q90 = np.asarray(q90, dtype=float)

    covered = (y_true >= q10) & (y_true <= q90)
    coverage_pct = float(100.0 * np.mean(covered))
    mean_width = float(np.mean(q90 - q10))

    def _pinball(y: np.ndarray, q_hat: np.ndarray, alpha: float) -> float:
        diff = y - q_hat
        return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))

    avg_pinball = (_pinball(y_true, q10, 0.10) + _pinball(y_true, q50, 0.50) + _pinball(y_true, q90, 0.90)) / 3.0

    return {
        "Coverage_80_pct": round(coverage_pct, 2),
        "Mean_Interval_Width": round(mean_width, 2),
        "Pinball_Loss": round(avg_pinball, 2),
    }


def evaluate_by_site(pred_df: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    """Break down MAE, RMSE, and WAPE per counter site."""
    rows = []
    for (site_id, site_name, city), grp in pred_df.groupby(["site_id", "site_name", "city"]):
        y_true = grp["bikes_total"].to_numpy()
        for m in model_cols:
            metrics = compute_metrics(y_true, grp[m].to_numpy())
            rows.append(
                {
                    "site_id": site_id,
                    "site_name": site_name,
                    "city": city,
                    "n_days": len(grp),
                    "mean_daily_bikes": round(float(np.mean(y_true)), 1),
                    "model": m,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def evaluate_by_regime(pred_df: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    """Break down model errors across Weekday vs. Holiday/Weekend and Dry vs. Rainy days."""
    df = pred_df.copy()

    def _day_type(row) -> str:
        if row["is_holiday"] == 1:
            return "Public Holiday"
        if row["is_weekend"] == 1:
            return "Weekend"
        return "Workday"

    df["day_regime"] = df.apply(_day_type, axis=1)
    df["weather_regime"] = np.where(df["is_rainy"] == 1, "Rainy (>=1mm)", "Dry (<1mm)")

    rows = []
    for slice_col in ["day_regime", "weather_regime"]:
        for regime_val, grp in df.groupby(slice_col):
            y_true = grp["bikes_total"].to_numpy()
            for m in model_cols:
                metrics = compute_metrics(y_true, grp[m].to_numpy())
                rows.append(
                    {
                        "dimension": slice_col,
                        "regime": regime_val,
                        "n_site_days": len(grp),
                        "model": m,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def plot_forecast_vs_actual(pred_df: pd.DataFrame, out_path: Path) -> str:
    """
    Plot daily actuals vs. GBDT forecast and conformalized 80% prediction interval [cqr_q10, cqr_q90]
    for the busiest counter site across the evaluation period.
    """
    busiest_id = pred_df.groupby("site_id")["bikes_total"].mean().idxmax()
    site_df = pred_df.loc[pred_df["site_id"] == busiest_id].sort_values("date")
    site_name = site_df["site_name"].iloc[0]
    city = site_df["city"].iloc[0]

    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=150)
    ax.fill_between(
        site_df["date"],
        site_df["cqr_q10"],
        site_df["cqr_q90"],
        color="#3b82f6",
        alpha=0.22,
        label="Conformalized 80% Interval (CQR)",
    )
    ax.plot(
        site_df["date"],
        site_df["bikes_total"],
        color="#111827",
        linewidth=1.5,
        label="Actual Daily Count",
    )
    ax.plot(
        site_df["date"],
        site_df["GBDT_Global"],
        color="#2563eb",
        linewidth=1.4,
        linestyle="--",
        label="GBDT Forecast",
    )

    if (site_df["date"] >= "2026-01-01").any():
        ax.axvline(
            pd.Timestamp("2026-01-01"),
            color="#dc2626",
            linestyle=":",
            linewidth=1.2,
            label="Jan 2026 Hold-Out Start",
        )

    ax.set_title(f"BikeCast Forecast vs. Actual — {site_name} ({city})", fontsize=12, fontweight="bold")
    ax.set_ylabel("Daily Bicycles")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return f"{site_name} ({city})"


def plot_error_by_site(site_metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal bar comparison of WAPE (%) across all 29 counter sites: Naive vs. GBDT."""
    piv = site_metrics_df.pivot(index="site_name", columns="model", values="WAPE_pct").dropna()
    piv = piv.sort_values("GBDT_Global", ascending=True)

    y = np.arange(len(piv))
    height = 0.38

    fig, ax = plt.subplots(figsize=(10, 8.5), dpi=150)
    ax.barh(y + height / 2, piv["Naive_LastWeek"], height=height, color="#9ca3af", label="Naive Last Week")
    ax.barh(y - height / 2, piv["GBDT_Global"], height=height, color="#2563eb", label="GBDT Global")

    ax.set_yticks(y)
    ax.set_yticklabels(piv.index, fontsize=8.5)
    ax.set_xlabel("WAPE (%) — Lower is Better")
    ax.set_title("Forecast Error (WAPE %) Across All 29 Counter Sites", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_quantile_coverage(pred_df: pd.DataFrame, out_path: Path) -> None:
    """Plot empirical 80% interval coverage (CQR by site, and Raw vs. CQR by regime)."""
    df = pred_df.copy()
    df["raw_covered"] = ((df["bikes_total"] >= df["q10"]) & (df["bikes_total"] <= df["q90"])).astype(float) * 100.0
    df["cqr_covered"] = (
        (df["bikes_total"] >= df["cqr_q10"]) & (df["bikes_total"] <= df["cqr_q90"])
    ).astype(float) * 100.0

    site_cov = df.groupby("site_name")["cqr_covered"].mean().sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.45, 1.05]})

    # Left panel: site-level CQR coverage distribution
    axes[0].barh(range(len(site_cov)), site_cov.values, color="#0ea5e9", alpha=0.85)
    axes[0].axvline(80.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Nominal Target (80%)")
    axes[0].set_yticks(range(len(site_cov)))
    axes[0].set_yticklabels(site_cov.index, fontsize=7.5)
    axes[0].set_xlim(0, 105)
    axes[0].set_xlabel("Empirical Coverage (%)")
    axes[0].set_title("Conformal 80% Interval Coverage by Site (CQR)", fontsize=11, fontweight="bold")
    axes[0].grid(True, axis="x", alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right panel: Raw vs. CQR regime-level coverage
    regime_labels = ["Workdays", "Weekends", "Holidays", "Dry Days", "Rainy Days"]
    masks = [
        (df["is_weekend"] == 0) & (df["is_holiday"] == 0),
        df["is_weekend"] == 1,
        df["is_holiday"] == 1,
        df["is_rainy"] == 0,
        df["is_rainy"] == 1,
    ]
    raw_vals = [df.loc[m, "raw_covered"].mean() for m in masks]
    cqr_vals = [df.loc[m, "cqr_covered"].mean() for m in masks]

    x = np.arange(len(regime_labels))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, raw_vals, width=w, color="#9ca3af", label="Raw Quantile")
    b2 = axes[1].bar(x + w / 2, cqr_vals, width=w, color="#2563eb", label="Conformal (CQR)")
    axes[1].axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Target (80%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regime_labels, rotation=20)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Empirical Coverage (%)")
    axes[1].set_title("Coverage by Regime: Raw vs. Conformal (CQR)", fontsize=11, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8)

    for bar, val in zip(b2, cqr_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)