# test_estimator.py
import cv2
from datetime import datetime
from water_pipeline.pipeline import get_water_level
from water_pipeline.estimator import WaterLevelEstimator
from water_pipeline.image_fetcher import get_frames_for

TARGET_TIME = datetime(2024, 1, 20, 13, 0)   # ตรงกับชื่อไฟล์

frames = get_frames_for(TARGET_TIME, window_minutes=10)
print(f"พบ {len(frames)} frames")

estimator = WaterLevelEstimator()

for img, ts in frames:
    level, info = get_water_level(img, debug=False, raise_on_failure=False)
    accepted = estimator.add(
        level=level,
        timestamp=ts.timestamp(),
        flagged=bool(info.get("seg_flagged", False)),
    )
    print(f"  {ts.strftime('%H:%M')}  level={level}  flagged={info.get('seg_flagged')}  accepted={accepted}")

result = estimator.commit()
print(f"\n--- Estimator Result ---")
print(f"discarded    : {result.discarded}")
print(f"discard_reason: {result.discard_reason}")
print(f"level_batch  : {result.level_batch:.3f} ม.")
print(f"level_ema    : {result.level_ema:.3f} ม.")
print(f"n_raw={result.n_raw}  n_accepted={result.n_accepted}  n_clean={result.n_clean}  n_flagged={result.n_flagged}")