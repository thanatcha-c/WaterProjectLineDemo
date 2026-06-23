# seed_history.py — run once to populate realistic history
import sqlite3, random, math
from datetime import datetime, timedelta

conn = sqlite3.connect("./water_level.db")
base = datetime.now() - timedelta(days=30)

for i in range(180):                          # 180 readings = ~30 days at 4h intervals
    ts = base + timedelta(hours=i * 4)
    level = round(13.0 + 2.0 * math.sin(i / 12) + random.gauss(0, 0.2), 2)
    conn.execute(
        "INSERT INTO water_readings (capture_at, water_level, trend) VALUES (?, ?, ?)",
        (ts.strftime("%Y-%m-%d %H:%M:%S"), level, "stable")
    )

conn.commit()
conn.close()
print("Seeded 180 readings across 30 days.")