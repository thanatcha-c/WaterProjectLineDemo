# test_single_frame.py
import cv2
from water_pipeline.pipeline import get_water_level

IMG_PATH = "simulated_stream/20240120_1300.PNG"   # เปลี่ยนเป็นภาพจริง

img = cv2.imread(IMG_PATH)
if img is None:
    print(f"ERROR: ไม่สามารถอ่านภาพได้ที่ {IMG_PATH}")
    exit()

print(f"ภาพโหลดสำเร็จ — shape: {img.shape}")

# ทดสอบแบบ production (debug=False)
level, info = get_water_level(img, debug=False, raise_on_failure=False)

print(f"\n--- ผลลัพธ์ ---")
print(f"ระดับน้ำ   : {level} ม.")
print(f"seg_flagged: {info['seg_flagged']}")
print(f"reg_passed : {info['reg_passed']}")
print(f"seg_passed : {info['seg_passed']}")
print(f"geo_passed : {info['geo_passed']}")
print(f"fail_stage : {info['fail_stage']}")
print(f"fail_reason: {info['fail_reason']}")