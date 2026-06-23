"""
check_db.py — Inspect the SQLite database without the sqlite3 CLI.

Usage:
    python scripts/check_db.py
"""

import sqlite3
import sys
import os

DB_PATH = "./water_level.db"


def section(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def main():
    if not os.path.exists(DB_PATH):
        print(f"Database not found: {DB_PATH}")
        print("Start the server first — init_db() creates it on startup.")
        sys.exit(1)

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
    except Exception as e:
        print(f"Cannot open database: {e}")
        sys.exit(1)

    # Water readings
    section("WATER READINGS (latest 10)")
    rows = conn.execute("""
        SELECT id, capture_at, water_level, trend
        FROM water_readings ORDER BY capture_at DESC LIMIT 10
    """).fetchall()
    if not rows:
        print("  (no readings yet)")
    else:
        print(f"  {'ID':<5} {'capture_at':<22} {'level (m)':<12} trend")
        print(f"  {'-'*55}")
        for r in rows:
            print(f"  {r['id']:<5} {r['capture_at']:<22} {r['water_level']:<12.3f} {r['trend']}")

    # Alert log
    section("ALERT LOG (latest 5)")
    rows = conn.execute("""
        SELECT id, fired_at, alert_type, current_level, reference_level, drop_magnitude
        FROM alert_log ORDER BY fired_at DESC LIMIT 5
    """).fetchall()
    if not rows:
        print("  (no alerts fired yet)")
    else:
        print(f"  {'ID':<5} {'fired_at':<22} {'type':<14} {'current':>9} {'ref':>9} {'drop':>7}")
        print(f"  {'-'*72}")
        for r in rows:
            print(
                f"  {r['id']:<5} {r['fired_at']:<22} {r['alert_type']:<14}"
                f" {r['current_level']:>9.3f} {r['reference_level']:>9.3f}"
                f" {r['drop_magnitude']:>7.3f}"
            )

    # Active users
    section("ACTIVE USERS")
    rows = conn.execute(
        "SELECT user_id, is_active, created_at FROM users ORDER BY created_at DESC"
    ).fetchall()
    if not rows:
        print("  (no users yet)")
    else:
        print(f"  {'user_id':<45} {'active':<8} created_at")
        print(f"  {'-'*75}")
        for r in rows:
            status = "✅" if r["is_active"] else "❌"
            print(f"  {r['user_id']:<45} {status:<8} {r['created_at']}")

    # Invite tokens
    section("INVITE TOKENS (latest 5)")
    rows = conn.execute("""
        SELECT token, created_at, used_at, used_by
        FROM invite_tokens ORDER BY created_at DESC LIMIT 5
    """).fetchall()
    if not rows:
        print("  (no tokens yet)")
    else:
        for r in rows:
            used = f"used by {r['used_by']} at {r['used_at']}" if r["used_at"] else "unused"
            print(f"  {r['token']:<22}  {used}")

    # Summary
    section("SUMMARY")
    total_r = conn.execute("SELECT COUNT(*) FROM water_readings").fetchone()[0]
    total_a = conn.execute("SELECT COUNT(*) FROM alert_log").fetchone()[0]
    total_u = conn.execute("SELECT COUNT(*) FROM users WHERE is_active=1").fetchone()[0]
    print(f"  Total readings : {total_r}")
    print(f"  Total alerts   : {total_a}")
    print(f"  Active users   : {total_u}")
    print()

    conn.close()


if __name__ == "__main__":
    main()