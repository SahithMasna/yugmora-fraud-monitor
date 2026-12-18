"""Dual-model fraud detection (Random Forest + Isolation Forest) for enterprise payouts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

THRESHOLD_INR = 50_000
THRESHOLD_MARGIN_INR = 5_000
FEATURE_COLUMNS = ["amount", "hour", "near_threshold"]


def is_near_threshold(amount: float) -> int:
    """Return 1 when amount falls within ₹5,000 of the ₹50,000 approval limit."""
    return int(abs(amount - THRESHOLD_INR) <= THRESHOLD_MARGIN_INR)


def generate_synthetic_payouts(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic enterprise payout data with ~5% fraud cases."""
    rng = np.random.default_rng(seed)
    n_fraud = max(1, round(n_rows * 0.05))
    n_legit = n_rows - n_fraud

    # Legitimate payouts mostly occur during business hours across varied amounts.
    legit_hours = rng.integers(8, 21, size=n_legit)
    legit_amounts = np.round(rng.uniform(1_500, 85_000, size=n_legit), 2)
    # Keep most legitimate rows away from the suspicious 45k-55k band for clarity.
    in_band = np.abs(legit_amounts - THRESHOLD_INR) <= THRESHOLD_MARGIN_INR
    legit_amounts[in_band] = np.round(rng.uniform(2_000, 40_000, size=in_band.sum()), 2)

    # Fraudulent payouts concentrate in off-hours (1-5 AM) and/or near ₹50,000.
    fraud_hours = np.where(
        rng.random(n_fraud) < 0.8,
        rng.integers(1, 6, size=n_fraud),
        rng.integers(0, 24, size=n_fraud),
    )
    fraud_amounts = np.where(
        rng.random(n_fraud) < 0.8,
        np.round(rng.uniform(46_000, 49_950, size=n_fraud), 2),
        np.round(rng.uniform(20_000, 75_000, size=n_fraud), 2),
    )

    amounts = np.concatenate([legit_amounts, fraud_amounts])
    hours = np.concatenate([legit_hours, fraud_hours])
    labels = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    df = pd.DataFrame(
        {
            "amount": amounts,
            "hour": hours,
            "near_threshold": [is_near_threshold(a) for a in amounts],
            "is_fraud": labels,
        }
    )
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def train_models() -> tuple[RandomForestClassifier, IsolationForest, dict]:
    """Train RandomForestClassifier + IsolationForest and evaluate on a held-out split."""
    df = generate_synthetic_payouts(n_rows=300, seed=42)
    X = df[FEATURE_COLUMNS]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    rf_clf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
    )
    rf_clf.fit(X_train, y_train)

    iso_forest = IsolationForest(
        contamination=0.05,
        random_state=42,
    )
    iso_forest.fit(X_train)

    y_pred = rf_clf.predict(X_test)
    metrics = {
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_size": int(len(y_test)),
        "feature_importances": {
            col: round(float(imp), 4)
            for col, imp in zip(FEATURE_COLUMNS, rf_clf.feature_importances_)
        },
    }
    return rf_clf, iso_forest, metrics


RF_MODEL, IF_MODEL, _MODEL_METRICS = train_models()


def get_model_metrics() -> dict:
    """Return held-out evaluation metrics and feature importances."""
    return {
        **_MODEL_METRICS,
        "feature_importances": dict(_MODEL_METRICS["feature_importances"]),
    }


def _build_reason(
    hour: int,
    near_threshold: int,
    if_flag: bool,
    risk_score: int,
) -> str:
    """Explain the key risk and anomaly signals in plain English."""
    signals: list[str] = []
    if 1 <= hour <= 5:
        signals.append(f"off-hours payout ({hour:02d}:00, between 1-5 AM)")
    elif hour < 7 or hour >= 22:
        signals.append(f"unusual late/early hour ({hour:02d}:00)")

    if near_threshold:
        signals.append("amount is near the ₹50,000 approval limit")

    if if_flag:
        signals.append("Isolation Forest flagged an outlier pattern")

    if signals:
        joined = "; ".join(signals)
        if risk_score >= 70:
            return f"High risk: {joined}."
        if risk_score >= 35:
            return f"Moderate risk: {joined}."
        return f"Low risk overall, though noted: {joined}."

    if risk_score >= 70:
        return "High risk based on learned payout patterns."
    if risk_score >= 35:
        return "Moderate risk based on payout amount and timing."
    return "Normal business-hours payout away from the ₹50,000 approval limit."


def score_transaction(amount: float, hour: int) -> tuple[float, bool, int, str]:
    """Return (rf_prob, if_flag, risk_score, reason) combining RF and Isolation Forest."""
    near_threshold = is_near_threshold(amount)
    features = pd.DataFrame(
        [{"amount": float(amount), "hour": int(hour), "near_threshold": near_threshold}]
    )
    rf_prob = round(float(RF_MODEL.predict_proba(features)[0][1]), 4)
    if_flag = bool(int(IF_MODEL.predict(features)[0]) == -1)

    weighted_score = 0.75 * (rf_prob * 100.0) + 0.25 * (100.0 if if_flag else 0.0)
    risk_score = max(0, min(100, round(weighted_score)))
    reason = _build_reason(int(hour), near_threshold, if_flag, risk_score)
    return rf_prob, if_flag, risk_score, reason
