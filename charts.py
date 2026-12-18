"""Matplotlib chart generation for fraud distribution, hourly spikes, and model metrics."""

from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from database import get_recent_alerts
from model import get_model_metrics

CHARTS_DIR = Path(__file__).resolve().parent / "static" / "charts"


def _ensure_charts_dir() -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    return CHARTS_DIR


def _atomic_save_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save figure via a temporary file and atomic replace for multi-worker safety."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{out_path.stem}_", suffix=".png", dir=out_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        plt.close(fig)


def _save_risk_distribution_chart(alerts: list[dict], out_path: Path) -> None:
    """Save bar chart counting stored Low, Medium, and High risk alerts."""
    counts = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    for alert in alerts:
        level = alert.get("risk_level", "")
        if level in counts:
            counts[level] += 1

    labels = ["Low Risk", "Medium Risk", "High Risk"]
    values = [counts[label] for label in labels]
    colors = ["#16a34a", "#d97706", "#dc2626"]

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=130)
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="#111827", linewidth=0.5)
    ax.set_title(f"Stored Alerts by Risk Level (n={len(alerts)})", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Alert Count", fontsize=9.5)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    top_pad = max(values, default=1) * 0.18 + 1
    ax.set_ylim(0, max(values, default=0) + top_pad)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + top_pad * 0.15,
            str(val),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#111827",
        )

    fig.tight_layout()
    _atomic_save_figure(fig, out_path)


def _save_anomaly_by_hour_chart(alerts: list[dict], out_path: Path) -> None:
    """Save average risk score by hour (0-23), highlighting the 1-5 AM off-hours spike."""
    scores_by_hour: dict[int, list[int]] = defaultdict(list)
    for alert in alerts:
        scores_by_hour[int(alert["hour"])].append(int(alert["risk_score"]))

    hours = list(range(24))
    avg_scores = [
        round(sum(scores_by_hour[h]) / len(scores_by_hour[h]), 1) if scores_by_hour[h] else 0.0
        for h in hours
    ]
    bar_colors = ["#dc2626" if 1 <= h <= 5 else "#2563eb" for h in hours]

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=130)
    ax.axvspan(0.5, 5.5, color="#fee2e2", alpha=0.75, label="Off-Hours Spike (1–5 AM)")
    ax.bar(hours, avg_scores, color=bar_colors, width=0.72, zorder=3)

    ax.set_title("Average Risk Score by Hour of Day (0–23)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Hour of Day", fontsize=9.5)
    ax.set_ylabel("Avg Risk Score (0–100)", fontsize=9.5)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.7, 23.7)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    _atomic_save_figure(fig, out_path)


def _save_model_metrics_chart(metrics: dict, out_path: Path) -> None:
    """Save horizontal bar chart of RF feature importances and held-out test metrics."""
    importances = metrics["feature_importances"]
    sorted_features = sorted(importances.items(), key=lambda item: item[1])
    feat_names = [name.replace("_", " ").title() for name, _ in sorted_features]
    feat_vals = [val for _, val in sorted_features]

    eval_names = ["F1-Score", "Recall", "Precision"]
    eval_vals = [metrics["f1"], metrics["recall"], metrics["precision"]]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 4.0), dpi=130)

    bars1 = ax1.barh(feat_names, feat_vals, color="#2563eb", height=0.55)
    ax1.set_title("Random Forest Feature Importances", fontsize=10.5, fontweight="bold", pad=6)
    ax1.set_xlim(0, 1.15)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, val in zip(bars1, feat_vals):
        ax1.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold")

    bars2 = ax2.barh(eval_names, eval_vals, color="#0d9488", height=0.55)
    ax2.set_title(f"Held-Out Test Metrics (n={metrics['test_size']})", fontsize=10.5, fontweight="bold", pad=6)
    ax2.set_xlim(0, 1.15)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars2, eval_vals):
        ax2.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout(pad=1.2)
    _atomic_save_figure(fig, out_path)


def generate_all_charts() -> dict[str, str]:
    """Regenerate all 3 analytics PNGs in static/charts/ and return static-relative paths."""
    charts_dir = _ensure_charts_dir()
    alerts = get_recent_alerts(limit=None)
    metrics = get_model_metrics()

    _save_risk_distribution_chart(alerts, charts_dir / "risk_distribution.png")
    _save_anomaly_by_hour_chart(alerts, charts_dir / "anomaly_by_hour.png")
    _save_model_metrics_chart(metrics, charts_dir / "model_metrics.png")

    return {
        "risk_distribution": "charts/risk_distribution.png",
        "anomaly_by_hour": "charts/anomaly_by_hour.png",
        "model_metrics": "charts/model_metrics.png",
    }
