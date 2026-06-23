"""
seed_history.py — Seed 8 days of water level history designed for weekly_drop alert.

Strategy
--------
Days 8–7 ago : peak ~23 m (high water, start of the week)
Days 7–1 ago : slow steady decline, ~0.10 m per reading (every 2h)
               no single step drops more than 0.15 m → no rapid_drop fires
Last 24h     : levels around 16.5–17.0 m → 24h delta < 2 m → no rapid_drop
Live tick    : pipeline produces ~16.xx m from real image
               7d peak ~23 m, current ~16.xx m → Δ ~6.5 m → weekly_drop fires ✅
               24h peak ~17 m, current ~16.xx m → Δ ~0.5 m → rapid_drop safe ✅

Usage:
    python seed_history.py
"""

import sqlite3
import random
from datetime import datetime, timedelta
from config import settings


def seed():
    conn = sqlite3.connect(settings.database_path)
    conn.execute("DELETE FROM water_readings")
    conn.execute("DELETE FROM alert_log")
    conn.commit()

    now         = datetime.now()
    total_ticks = 8 * 12   # 8 days × 12 readings/day (every 2h) = 96 readings

    # Water level profile across 96 ticks
    # tick 0  = 8 days ago  → level ~23.0 m  (weekly peak)
    # tick 95 = 2h ago      → level ~16.8 m  (just before live tick)
    # Drop = 23.0 - 16.8 = 6.2 m over 96 ticks = ~0.065 m per tick — very gradual
    START_LEVEL = 23.0
    END_LEVEL   = 16.8    # 2h before now — live tick will add ~16.xx → Δ > 6 m

    rows = []
    for i in range(total_ticks):
        capture_at = now - timedelta(hours=(total_ticks - i) * 2)

        # Linear decline + tiny noise — no step ever exceeds 0.15 m
        progress   = i / (total_ticks - 1)
        base_level = START_LEVEL - (START_LEVEL - END_LEVEL) * progress
        level      = round(base_level + random.gauss(0, 0.04), 3)

        # Trend — always falling gently
        trend = "falling"

        rows.append((
            capture_at.strftime("%Y-%m-%d %H:%M:%S"),
            level,
            trend,
        ))

    conn.executemany(
        "INSERT INTO water_readings (capture_at, water_level, trend) VALUES (?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()

    # Verify the deltas look safe
    levels   = [r[1] for r in rows]
    max_step = max(abs(levels[i] - levels[i-1]) for i in range(1, len(levels)))
    peak_7d  = max(levels)
    last_24h = levels[-12:]   # last 12 readings = last 24h
    peak_24h = max(last_24h)

    print(f"Seeded {len(rows)} readings")
    print(f"  From       : {rows[0][0]}  ({levels[0]:.3f} m)")
    print(f"  To         : {rows[-1][0]}  ({levels[-1]:.3f} m)")
    print(f"  7d peak    : {peak_7d:.3f} m")
    print(f"  24h peak   : {peak_24h:.3f} m")
    print(f"  Max step   : {max_step:.3f} m  (safe if < 2.0 m → no rapid_drop)")
    print()
    print(f"  Expected live tick level : ~16.xx m (from real image)")
    print(f"  7d drop    : ~{peak_7d - 16.3:.2f} m  (alert if ≥ 6.0 m) ✅")
    print(f"  24h drop   : ~{peak_24h - 16.3:.2f} m  (alert if ≥ 2.0 m) — should be safe ✅")


if __name__ == "__main__":
    seed()