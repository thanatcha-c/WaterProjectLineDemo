"""
database.py — SQLite persistence layer.

Owns the schema (four tables) and every query function used in the app.
The get_db() context manager handles connection lifecycle, WAL mode,
foreign-key enforcement, and commit/rollback.

Tables
------
users           : registered LINE users (soft-delete via is_active)
invite_tokens   : single-use access tokens
water_readings  : pipeline output — one row per 2-hour tick
alert_log       : record of every fired anomaly alert
"""

import sqlite3
from contextlib import contextmanager
from config import settings


@contextmanager
def get_db():
    # WAL mode allows concurrent reads during scheduler writes
    conn = sqlite3.connect(settings.database_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create all tables and indexes if they don't exist."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id     TEXT PRIMARY KEY,
                is_active   INTEGER NOT NULL DEFAULT 1,
                created_at  TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS invite_tokens (
                token       TEXT PRIMARY KEY,
                created_at  TEXT NOT NULL DEFAULT (datetime('now')),
                used_at     TEXT,       -- NULL until redeemed
                used_by     TEXT        -- LINE user_id of redeemer
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS water_readings (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                capture_at   TEXT NOT NULL DEFAULT (datetime('now')),
                water_level  REAL NOT NULL,
                trend        TEXT NOT NULL DEFAULT 'stable'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alert_log (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                fired_at         TEXT NOT NULL DEFAULT (datetime('now')),
                alert_type       TEXT NOT NULL,   -- "rapid_drop" | "weekly_drop"
                current_level    REAL NOT NULL,
                reference_level  REAL NOT NULL,
                drop_magnitude   REAL NOT NULL
            )
        """)
        # Index on capture_at — alert queries filter by time range on every tick
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_readings_capture_at
            ON water_readings(capture_at)
        """)
    print("Database initialized.")


# Users

def get_all_active_users() -> list[str]:
    """Return list of LINE user_ids for all active users."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT user_id FROM users WHERE is_active = 1"
        ).fetchall()
    return [row["user_id"] for row in rows]


def add_user(user_id: str):
    """Insert a user, or reactivate if they were soft-deleted."""
    with get_db() as conn:
        conn.execute("""
            INSERT INTO users (user_id) VALUES (?)
            ON CONFLICT(user_id) DO UPDATE SET is_active = 1
        """, (user_id,))


def remove_user(user_id: str):
    """Soft-delete a user — they remain in DB but stop receiving broadcasts."""
    with get_db() as conn:
        conn.execute(
            "UPDATE users SET is_active = 0 WHERE user_id = ?", (user_id,)
        )


def is_authorized(user_id: str) -> bool:
    """Return True if user exists and is active."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT 1 FROM users WHERE user_id = ? AND is_active = 1", (user_id,)
        ).fetchone()
    return row is not None


# Invite tokens


def insert_token(token: str):
    """Store a new unused invite token."""
    with get_db() as conn:
        conn.execute("INSERT INTO invite_tokens (token) VALUES (?)", (token,))


def get_token(token: str) -> dict | None:
    """Return token row or None if not found."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM invite_tokens WHERE token = ?", (token,)
        ).fetchone()
    return dict(row) if row else None


def redeem_token(token: str, user_id: str):
    """Mark token as used and register the user in one atomic transaction."""
    with get_db() as conn:
        conn.execute("""
            UPDATE invite_tokens SET used_at = datetime('now'), used_by = ?
            WHERE token = ?
        """, (user_id, token))
        conn.execute("""
            INSERT INTO users (user_id) VALUES (?)
            ON CONFLICT(user_id) DO UPDATE SET is_active = 1
        """, (user_id,))


# Water readings

def insert_water_reading(
    water_level: float,
    trend: str = "stable",
    capture_at: str | None = None,
):
    """
    Persist one pipeline reading.

    capture_at: ISO datetime string — from image filename timestamp (real pipeline)
                or from the simulated clock (interval mode).
                Defaults to datetime('now') if not provided.
    """
    with get_db() as conn:
        if capture_at:
            conn.execute(
                "INSERT INTO water_readings (capture_at, water_level, trend) VALUES (?, ?, ?)",
                (capture_at, water_level, trend),
            )
        else:
            conn.execute(
                "INSERT INTO water_readings (water_level, trend) VALUES (?, ?)",
                (water_level, trend),
            )


def get_latest_reading() -> dict | None:
    """Return the most recent water reading."""
    with get_db() as conn:
        row = conn.execute("""
            SELECT water_level, trend, capture_at FROM water_readings
            ORDER BY capture_at DESC LIMIT 1
        """).fetchone()
    return dict(row) if row else None


def get_max_level_24h() -> float | None:
    """Return the peak water level in the past 24 hours — used by rapid-drop check."""
    with get_db() as conn:
        row = conn.execute("""
            SELECT MAX(water_level) AS max_level FROM water_readings
            WHERE capture_at >= datetime('now', '-24 hours')
        """).fetchone()
    return row["max_level"] if row else None


def get_max_level_7d() -> float | None:
    """Return the peak water level in the past 7 days — used by weekly-drop check."""
    with get_db() as conn:
        row = conn.execute("""
            SELECT MAX(water_level) AS max_level FROM water_readings
            WHERE capture_at >= datetime('now', '-7 days')
        """).fetchone()
    return row["max_level"] if row else None


def get_readings_7d() -> list[dict]:
    """Return all readings from the past 7 days, oldest first."""
    with get_db() as conn:
        rows = conn.execute("""
            SELECT water_level, trend, capture_at FROM water_readings
            WHERE capture_at >= datetime('now', '-7 days')
            ORDER BY capture_at ASC
        """).fetchall()
    return [dict(r) for r in rows]


def get_readings_30d() -> list[dict]:
    """
    Return daily average readings from the past 30 days, oldest first.
    Aggregated by day to avoid plotting every raw 2-hour reading on the chart.
    """
    with get_db() as conn:
        rows = conn.execute("""
            SELECT DATE(capture_at) AS day,
                   AVG(water_level) AS avg_level,
                   MAX(water_level) AS max_level,
                   MIN(water_level) AS min_level
            FROM water_readings
            WHERE capture_at >= datetime('now', '-30 days')
            GROUP BY DATE(capture_at)
            ORDER BY day ASC
        """).fetchall()
    return [dict(r) for r in rows]


# Alert log

def insert_alert(
    alert_type: str,
    current_level: float,
    reference_level: float,
    drop_magnitude: float,
):
    """Record a fired alert for audit history."""
    with get_db() as conn:
        conn.execute("""
            INSERT INTO alert_log (alert_type, current_level, reference_level, drop_magnitude)
            VALUES (?, ?, ?, ?)
        """, (alert_type, current_level, reference_level, drop_magnitude))