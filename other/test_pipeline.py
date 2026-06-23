# test_pipeline.py — run manually to demo end-to-end without mock data
# Usage: python test_pipeline.py

from datetime import datetime
from water_pipeline.image_fetcher import get_frames_for, get_capture_at
from db.database import insert_water_reading
from notification.alerts import check as alert_check

TARGET_TIME = datetime(2024, 1, 20, 13, 15)   # must match your image filenames

frames = get_frames_for(TARGET_TIME, window_minutes=2)
if not frames:
    print("No frames found — check image filenames match TARGET_TIME date")
    exit()

print(f"Fetched {len(frames)} frames:")
for img, ts in frames:
    print(f"  {ts}  shape={img.shape}")

capture_at = get_capture_at(frames)

# Manually set the water level here (what the CV pipeline would produce)
# Replace with real measurement once process_image.py is implemented
MEASURED_LEVEL = 1.2

insert_water_reading(
    water_level=MEASURED_LEVEL,
    trend="stable",
    capture_at=capture_at.strftime("%Y-%m-%d %H:%M:%S"),
)
print(f"Saved: level={MEASURED_LEVEL} m  capture_at={capture_at}")

# Runs alert checks against DB history — fires LINE broadcast if threshold exceeded
alert_check(MEASURED_LEVEL)
print("Done — check LINE for alerts and python check_db.py for DB state")