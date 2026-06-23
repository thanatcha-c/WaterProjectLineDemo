"""
check_db.py — Quick DB inspection without needing the sqlite3 CLI.
Run anytime from the VS Code terminal:

    python check_db.py
"""

import sqlite3

DB_PATH = "./water_level.db"


def section(title: str):
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")


def run():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # --- Water readings ---
    section("WATER READINGS (latest 10)")
    rows = conn.execute("""
        SELECT id, capture_at, water_level, trend
        FROM water_readings
        ORDER BY capture_at DESC
        LIMIT 10
    """).fetchall()

    if not rows:
        print("  (no readings yet)")
    else:
        print(f"  {'ID':<5} {'capture_at':<22} {'level (m)':<12} {'trend'}")
        print(f"  {'-'*55}")
        for r in rows:
            print(f"  {r['id']:<5} {r['capture_at']:<22} {r['water_level']:<12.2f} {r['trend']}")

    # --- Alert log ---
    section("ALERT LOG (latest 5)")
    rows = conn.execute("""
        SELECT id, fired_at, alert_type, current_level, reference_level, drop_magnitude
        FROM alert_log
        ORDER BY fired_at DESC
        LIMIT 5
    """).fetchall()

    if not rows:
        print("  (no alerts fired yet)")
    else:
        print(f"  {'ID':<5} {'fired_at':<22} {'type':<14} {'current':>9} {'reference':>11} {'drop':>7}")
        print(f"  {'-'*72}")
        for r in rows:
            print(
                f"  {r['id']:<5} {r['fired_at']:<22} {r['alert_type']:<14} "
                f"{r['current_level']:>9.2f} {r['reference_level']:>11.2f} {r['drop_magnitude']:>7.2f}"
            )

    # --- Active users ---
    section("ACTIVE USERS")
    rows = conn.execute("""
        SELECT user_id, is_active, created_at
        FROM users
        ORDER BY created_at DESC
    """).fetchall()

    if not rows:
        print("  (no users yet)")
    else:
        print(f"  {'user_id':<45} {'active':<8} {'created_at'}")
        print(f"  {'-'*75}")
        for r in rows:
            status = "✅" if r["is_active"] else "❌"
            print(f"  {r['user_id']:<45} {status:<8} {r['created_at']}")

    # --- Summary counts ---
    section("SUMMARY")
    total_readings = conn.execute("SELECT COUNT(*) FROM water_readings").fetchone()[0]
    total_alerts   = conn.execute("SELECT COUNT(*) FROM alert_log").fetchone()[0]
    total_users    = conn.execute("SELECT COUNT(*) FROM users WHERE is_active = 1").fetchone()[0]
    print(f"  Total readings : {total_readings}")
    print(f"  Total alerts   : {total_alerts}")
    print(f"  Active users   : {total_users}")
    print()

    conn.close()


if __name__ == "__main__":
    run()