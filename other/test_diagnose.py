# test_diagnostic.py — รันแล้วส่ง output ทั้งหมดมาให้ดู
import cv2
from datetime import datetime
from water_pipeline.pipeline import get_water_level
from water_pipeline.estimator import WaterLevelEstimator
from water_pipeline.image_fetcher import get_frames_for, stream_status

TARGET_TIME = datetime(2024, 1, 20, 13, 0)   # เปลี่ยนให้ตรงกับชื่อไฟล์

# ── 1. ดูว่าไฟล์ใน simulated_stream มีอะไรบ้าง ──
print("=== Stream Status ===")
status = stream_status()
for k, v in status.items():
    print(f"  {k}: {v}")

# ── 2. ดู frames ที่ fetcher เจอ ──
print(f"\n=== Frames for {TARGET_TIME} ===")
frames = get_frames_for(TARGET_TIME, window_minutes=10)
print(f"  พบ {len(frames)} frames")
for img, ts in frames:
    print(f"  {ts.strftime('%Y-%m-%d %H:%M:%S')}  shape={img.shape}")

if not frames:
    print("  ไม่พบ frame — หยุด")
    exit()

# ── 3. รัน pipeline แต่ละ frame ──
print("\n=== Pipeline per frame ===")
estimator = WaterLevelEstimator(min_gap_seconds=0)   # ปิด gap filter เพื่อ debug

for img, ts in frames:
    level, info = get_water_level(img, debug=False, raise_on_failure=False)
    accepted = estimator.add(
        level=level,
        timestamp=ts.timestamp(),
        flagged=bool(info.get("seg_flagged", False)),
    )
    print(f"  {ts.strftime('%H:%M:%S')}")
    print(f"    level={level}  accepted={accepted}")
    print(f"    reg_passed={info['reg_passed']}  seg_passed={info['seg_passed']}  geo_passed={info['geo_passed']}")
    print(f"    fail_stage={info['fail_stage']}  fail_reason={info['fail_reason']}")
    print(f"    seg_flagged={info['seg_flagged']}")

# ── 4. commit ──
print(f"\n=== Estimator buffer before commit ===")
print(f"  buffer_size: {estimator.buffer_size}")

result = estimator.commit()
print(f"\n=== Estimator Result ===")
print(f"  discarded    : {result.discarded}")
print(f"  discard_reason: {result.discard_reason}")
print(f"  n_raw        : {result.n_raw}")
print(f"  n_accepted   : {result.n_accepted}")
print(f"  n_clean      : {result.n_clean}")
print(f"  n_flagged    : {result.n_flagged}")
print(f"  flag_ratio   : {result.flag_ratio:.2f}")
if not result.discarded:
    print(f"  level_batch  : {result.level_batch:.3f} ม.")
    print(f"  level_ema    : {result.level_ema:.3f} ม.")