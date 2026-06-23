
IMAGE_SIZE = (1280, 720)
INPAINT_ROIS = [(3, 0, 630, 51), (0, 66, 357, 48)]

DAY_NIGHT_THRESHOLD = 5
VERY_DARK_THRESHOLD = 0.6

ROI = (280, 250, 1000, 1000)
BLOCK_SIZE = 16

MODEL_PATH = "water_pipeline/assets/water_segformer_best.pth"
REF_PATH   = "water_pipeline/assets/ref.PNG"
REF_DARK_PATH = "water_pipeline/assets/ref_dark.PNG"

ALL_CALIBRATION_POINTS = [
    [   # Ruler 1
        (675, 503, 33.0),
        (887, 765, 16.0),
        (967, 863,  4.0),
    ],
    [   # Ruler 2
        (562, 654, 33.0),
        (840, 978, 16.0),
        (925, 1079, 4.0),
    ],
    [   # Ruler 3
        (629, 566, 33.0),
        (860, 852, 16.0),
        (936, 945,  4.0),
    ],
]

# ── Quality gate thresholds ───────────────────────────────────────────────────
# Registration — combined score gate (tuned from 369-image dataset)
# score = (dy_std/80)² + (scale_change/0.08)² + (persp_max/5e-5)²
REG_BLUR_KSIZE         = 5      # Gaussian blur kernel before enhance_gamma_clahe
REG_COMBINED_THRESHOLD = 2.794
REG_W_DY               = 1.0 / 80.0   # dy_std normaliser
REG_W_SCALE            = 1.0 / 0.08   # scale_change normaliser
REG_W_PERSP            = 1.0 / 5e-5   # persp_max normaliser
REG_MAX_ROTATION_DEG   = 10.0         # hard limit — physically impossible rotation
REG_MIN_MATCHES        = 150          # hard limit — too few matches to trust H
SEG_MIN_COVERAGE      = 0.02   # fraction of ROI — mask too small = nothing detected
SEG_SMOOTHNESS_FLAG_THR      = 1.4    # boundary smoothness above this → flag (not hard fail)
GEO_MAX_STD                  = 1.0    # metres
GEO_MIN_RULERS               = 2
OVERFLOW_LEVEL = 35.0


# Denoising parameters post-registration (day/night)
DENOISE_PARAMS = {
    "day":   {"h": 5,  "hColor": 5,  "templateWindowSize": 7, "searchWindowSize": 17},
    "night": {"h": 7, "hColor": 7, "templateWindowSize": 7, "searchWindowSize": 25},
}