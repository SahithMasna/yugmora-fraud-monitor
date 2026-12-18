"""SQLite persistence layer for scored transactions and analyst reviews."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "fraud_monitor.db"
VALID_REVIEW_STATUSES = ("Confirmed Fraud", "False Positive")


def get_connection() -> sqlite3.Connection:
    """Open a SQLite connection with row access by column name."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create the transactions, predictions, and analyst_reviews tables if needed."""
    with get_connection() as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                amount REAL NOT NULL,
                hour INTEGER NOT NULL,
                source TEXT NOT NULL,
                vendor TEXT NOT NULL DEFAULT '',
                department TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                tx_id INTEGER PRIMARY KEY,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                reason TEXT NOT NULL,
                FOREIGN KEY (tx_id) REFERENCES transactions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS analyst_reviews (
                tx_id INTEGER PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'Pending',
                reviewed_at TEXT,
                FOREIGN KEY (tx_id) REFERENCES transactions(id) ON DELETE CASCADE
            );
            """
        )


def _now_timestamp() -> str:
    """Return a readable local timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _insert_one(
    conn: sqlite3.Connection,
    amount: float,
    hour: int,
    source: str,
    risk_score: int,
    risk_level: str,
    reason: str,
    vendor: str = "",
    department: str = "",
    created_at: str | None = None,
) -> int:
    """Insert a transaction, its prediction, and a Pending analyst review row."""
    timestamp = created_at or _now_timestamp()
    cur = conn.execute(
        """
        INSERT INTO transactions (amount, hour, source, vendor, department, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (float(amount), int(hour), source, vendor.strip(), department.strip(), timestamp),
    )
    tx_id = int(cur.lastrowid)

    conn.execute(
        """
        INSERT INTO predictions (tx_id, risk_score, risk_level, reason)
        VALUES (?, ?, ?, ?)
        """,
        (tx_id, int(risk_score), risk_level, reason),
    )
    conn.execute(
        """
        INSERT INTO analyst_reviews (tx_id, status, reviewed_at)
        VALUES (?, 'Pending', NULL)
        """,
        (tx_id,),
    )
    return tx_id


def save_scored_transaction(
    amount: float,
    hour: int,
    source: str,
    risk_score: int,
    risk_level: str,
    reason: str,
    vendor: str = "",
    department: str = "",
) -> int:
    """Persist one scored transaction and return its generated tx_id."""
    with get_connection() as conn:
        return _insert_one(
            conn=conn,
            amount=amount,
            hour=hour,
            source=source,
            risk_score=risk_score,
            risk_level=risk_level,
            reason=reason,
            vendor=vendor,
            department=department,
        )


def save_batch_transactions(scored_rows: list[dict]) -> int:
    """Persist a batch of scored transactions in a single atomic transaction."""
    if not scored_rows:
        return 0
    timestamp = _now_timestamp()
    with get_connection() as conn:
        for row in scored_rows:
            _insert_one(
                conn=conn,
                amount=row["amount"],
                hour=row["hour"],
                source=row["source"],
                risk_score=row["risk_score"],
                risk_level=row["risk_level"],
                reason=row["reason"],
                vendor=row.get("vendor", ""),
                department=row.get("department", ""),
                created_at=timestamp,
            )
    return len(scored_rows)


def update_review_status(tx_id: int, status: str) -> bool:
    """Update analyst_reviews.status for a transaction to Confirmed Fraud or False Positive."""
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Invalid review status: {status}")

    with get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE analyst_reviews
            SET status = ?, reviewed_at = ?
            WHERE tx_id = ?
            """,
            (status, _now_timestamp(), int(tx_id)),
        )
        return cur.rowcount > 0


def get_recent_alerts(limit: int | None = 100) -> list[dict]:
    """Return scored transactions ordered by highest risk_score, then newest id."""
    query = """
        SELECT
            t.id AS tx_id,
            t.amount,
            t.hour,
            t.source,
            t.vendor,
            t.department,
            t.created_at,
            p.risk_score,
            p.risk_level,
            p.reason,
            r.status AS review_status,
            r.reviewed_at
        FROM transactions t
        JOIN predictions p ON p.tx_id = t.id
        JOIN analyst_reviews r ON r.tx_id = t.id
        ORDER BY p.risk_score DESC, t.id DESC
    """
    params: tuple[int, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (int(limit),)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
