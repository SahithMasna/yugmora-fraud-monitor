"""Flask app for dual-model fraud scoring, batch CSV uploads, analytics charts, and review."""

from __future__ import annotations

import csv
import io
import os
import time

import pandas as pd
from flask import Flask, Response, flash, redirect, render_template, request, url_for

from charts import generate_all_charts
from database import (
    VALID_REVIEW_STATUSES,
    get_recent_alerts,
    init_db,
    save_batch_transactions,
    save_scored_transaction,
    update_review_status,
)
from model import get_model_metrics, score_transaction

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "mini-fraud-demo-local-key")


def initialize_app() -> dict[str, str]:
    """Ensure SQLite tables and static/charts/ PNGs exist on startup."""
    init_db()
    return generate_all_charts()


CHART_PATHS = initialize_app()

SAMPLE_PAYOUTS = [
    {"amount": 49850.00, "hour": 3, "vendor": "Apex Logistics Ltd", "department": "Operations"},
    {"amount": 49200.00, "hour": 2, "vendor": "Vertex Cloud Ops", "department": "IT"},
    {"amount": 47950.00, "hour": 4, "vendor": "Nimbus Supplies", "department": "Procurement"},
    {"amount": 49900.00, "hour": 14, "vendor": "Horizon Consulting", "department": "Finance"},
    {"amount": 46500.00, "hour": 1, "vendor": "Delta Facilities", "department": "Admin"},
    {"amount": 12400.00, "hour": 3, "vendor": "NightShift Courier", "department": "Logistics"},
    {"amount": 18900.00, "hour": 2, "vendor": "Metro Fleet Care", "department": "Operations"},
    {"amount": 15200.00, "hour": 11, "vendor": "BlueWave Tech", "department": "Engineering"},
    {"amount": 28400.00, "hour": 15, "vendor": "Kiran Office Mart", "department": "Admin"},
    {"amount": 8750.00, "hour": 10, "vendor": "FreshBrew Pantry", "department": "HR"},
    {"amount": 34200.00, "hour": 16, "vendor": "Sterling Hardware", "department": "IT"},
    {"amount": 6400.00, "hour": 12, "vendor": "CityPrint Studio", "department": "Marketing"},
    {"amount": 22900.00, "hour": 14, "vendor": "Surya Telecom", "department": "IT"},
    {"amount": 71500.00, "hour": 13, "vendor": "Orion Industrial", "department": "Manufacturing"},
    {"amount": 11800.00, "hour": 9, "vendor": "GreenLeaf Travel", "department": "Sales"},
    {"amount": 39100.00, "hour": 17, "vendor": "Prime Legal LLP", "department": "Legal"},
    {"amount": 19600.00, "hour": 11, "vendor": "BrightSpark Events", "department": "Marketing"},
    {"amount": 5400.00, "hour": 15, "vendor": "Rapid Stationery", "department": "Admin"},
    {"amount": 62300.00, "hour": 16, "vendor": "Aegis Security", "department": "Facilities"},
    {"amount": 27500.00, "hour": 10, "vendor": "Nova Analytics", "department": "Finance"},
]


def _risk_level(score: int) -> tuple[str, str]:
    """Map numeric risk score to a badge CSS class and label."""
    if score >= 70:
        return "red", "High Risk"
    if score >= 35:
        return "amber", "Medium Risk"
    return "green", "Low Risk"


def _validate_payout(amount_raw: object, hour_raw: object) -> tuple[float, int]:
    """Parse and validate payout amount and 24-hour clock hour."""
    try:
        amount = float(amount_raw)
        hour_float = float(hour_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Amount and hour must be numeric.") from exc

    if pd.isna(amount) or pd.isna(hour_float):
        raise ValueError("Amount and hour cannot be blank.")
    if amount < 0:
        raise ValueError("Amount must be non-negative.")
    if not hour_float.is_integer():
        raise ValueError("Hour must be a whole number between 0 and 23.")

    hour = int(hour_float)
    if not 0 <= hour <= 23:
        raise ValueError("Hour must be between 0 and 23.")
    return amount, hour


def _format_alerts() -> list[dict]:
    """Fetch recent alerts and attach display formatting fields."""
    badge_by_level = {
        "High Risk": "red",
        "Medium Risk": "amber",
        "Low Risk": "green",
    }
    alerts = get_recent_alerts(limit=100)
    for alert in alerts:
        alert["amount_display"] = f"₹{alert['amount']:,.2f}"
        alert["hour_display"] = f"{alert['hour']:02d}:00"
        alert["badge_color"] = badge_by_level.get(alert["risk_level"], _risk_level(alert["risk_score"])[0])
    return alerts


def generate_sample_csv_text() -> str:
    """Build the 20-row sample CSV payload as a UTF-8 string."""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=["amount", "hour", "vendor", "department"],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(SAMPLE_PAYOUTS)
    return output.getvalue()


@app.route("/", methods=["GET", "POST"])
def index():
    """Render the scorer, batch upload, analytics charts, and recent scored alerts."""
    global CHART_PATHS

    result = None
    error = None
    amount_val = ""
    hour_val = ""

    if request.method == "POST":
        amount_val = request.form.get("amount", "").strip()
        hour_val = request.form.get("hour", "").strip()
        try:
            amount, hour = _validate_payout(amount_val, hour_val)
            rf_prob, if_flag, risk_score, reason = score_transaction(amount, hour)
            badge_color, risk_label = _risk_level(risk_score)
            tx_id = save_scored_transaction(
                amount=amount,
                hour=hour,
                source="Single Form",
                risk_score=risk_score,
                risk_level=risk_label,
                reason=reason,
            )
            CHART_PATHS = generate_all_charts()
            result = {
                "tx_id": tx_id,
                "amount": f"₹{amount:,.2f}",
                "hour": f"{hour:02d}:00",
                "rf_prob_pct": f"{rf_prob * 100:.1f}%",
                "if_flag": if_flag,
                "risk_score": risk_score,
                "risk_label": risk_label,
                "badge_color": badge_color,
                "reason": reason,
            }
        except ValueError as exc:
            error = str(exc)

    alerts = _format_alerts()
    metrics = get_model_metrics()
    return render_template(
        "index.html",
        result=result,
        error=error,
        amount_val=amount_val,
        hour_val=hour_val,
        alerts=alerts,
        charts=CHART_PATHS,
        chart_version=int(time.time()),
        metrics=metrics,
    )


@app.route("/upload", methods=["POST"])
def upload_csv():
    """Score every row of an uploaded CSV file, persist to SQLite, and refresh charts."""
    global CHART_PATHS

    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        flash("Please choose a CSV file to upload.", "error")
        return redirect(url_for("index"))

    try:
        raw_bytes = uploaded.read()
        if not raw_bytes:
            raise ValueError("Uploaded CSV file is empty.")
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        flash(f"Could not read CSV file: {exc}", "error")
        return redirect(url_for("index"))

    df.columns = [str(col).strip().lower() for col in df.columns]
    if not {"amount", "hour"}.issubset(df.columns):
        flash("CSV must include 'amount' and 'hour' columns.", "error")
        return redirect(url_for("index"))
    if df.empty:
        flash("CSV contains headers only and no transaction rows.", "error")
        return redirect(url_for("index"))

    scored_rows: list[dict] = []
    for idx, row in df.iterrows():
        try:
            amount, hour = _validate_payout(row["amount"], row["hour"])
        except ValueError as exc:
            flash(f"Row {idx + 2} is invalid: {exc}", "error")
            return redirect(url_for("index"))

        vendor_raw = row["vendor"] if "vendor" in df.columns else ""
        dept_raw = row["department"] if "department" in df.columns else ""
        vendor = "" if pd.isna(vendor_raw) else str(vendor_raw).strip()
        department = "" if pd.isna(dept_raw) else str(dept_raw).strip()

        _, _, risk_score, reason = score_transaction(amount, hour)
        _, risk_level = _risk_level(risk_score)
        scored_rows.append(
            {
                "amount": amount,
                "hour": hour,
                "source": "CSV Upload",
                "vendor": vendor,
                "department": department,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "reason": reason,
            }
        )

    saved_count = save_batch_transactions(scored_rows)
    CHART_PATHS = generate_all_charts()
    high_risk_count = sum(1 for row in scored_rows if row["risk_score"] >= 70)
    flash(
        f"Scored and saved {saved_count} transactions from {uploaded.filename} ({high_risk_count} high-risk alerts).",
        "success",
    )
    return redirect(url_for("index"))


@app.route("/review/<int:tx_id>", methods=["POST"])
def review_alert(tx_id: int):
    """Update analyst review status for a scored transaction."""
    status = request.form.get("status", "").strip()
    if status not in VALID_REVIEW_STATUSES:
        flash("Invalid analyst review status.", "error")
        return redirect(url_for("index"))

    updated = update_review_status(tx_id, status)
    if updated:
        flash(f"Transaction #{tx_id} marked as {status}.", "success")
    else:
        flash(f"Transaction #{tx_id} was not found.", "error")
    return redirect(url_for("index"))


@app.route("/download-sample", methods=["GET"])
def download_sample():
    """Return a 20-row sample CSV with planted off-hours and near-threshold payouts."""
    csv_text = generate_sample_csv_text()
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_payouts.csv"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    app.run(host=host, port=port, debug=False)
