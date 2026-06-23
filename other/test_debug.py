# test_debug.py
import cv2
from water_pipeline.pipeline import get_water_level

img = cv2.imread("simulated_stream/20240120_1300.PNG")

level, dbg = get_water_level(img, debug=True, raise_on_failure=False)

print(f"ระดับน้ำ    : {level}")
print(f"very_dark   : {dbg.get('very_dark')}")
print(f"ref_used    : {dbg.get('ref_used')}")
print(f"seg_flagged : {dbg.get('seg_flagged')}")
print(f"smoothness  : {dbg.get('smoothness')}")
print(f"fail_stage  : {dbg.get('fail_stage')}")

# ดู geometry result
geo = dbg.get("geometry_result", {}) 
print(f"geometry    : {geo}")

# แสดงภาพ mask (ต้องมี display)
import numpy as np
mask = dbg.get("mask_clean")
if mask is not None:
    cv2.imshow("mask_clean", mask * 255)
    cv2.waitKey(0)
    cv2.destroyAllWindows()  