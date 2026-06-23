import cv2
import numpy as np
from water_pipeline.config import DAY_NIGHT_THRESHOLD, VERY_DARK_THRESHOLD


def compute_darkness_score(img: np.ndarray, debug=False) -> float:
    """
    Returns score in [0,1].
    1 = completely dark, 0 = bright.

    Uses median L instead of mean to be robust against bright IR spots
    or floodlights that pull the mean up in otherwise dark night scenes.
    Also measures the fraction of pixels below two thresholds to capture
    the mixed bright/dark structure of IR-lit night images.
    """
    lab    = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L      = lab[:, :, 0].astype(np.float32)
    mean_L   = float(np.mean(L))   / 255.0
    median_L = float(np.median(L)) / 255.0
    dark_ratio      = float(np.mean(L < 30))   # fraction very dark
    mid_dark_ratio  = float(np.mean(L < 80))   # fraction moderately dark
    # Median is the primary signal — robust to bright IR patches.
    # dark_ratio catches scenes that are almost entirely dark.
    # mid_dark_ratio handles mixed bright/dark night scenes.
    darkness_score = float(np.clip(
        (1.0 - median_L) * 0.5
        + dark_ratio     * 0.3
        + mid_dark_ratio * 0.2,
        0.0, 1.0
    ))

    if debug:
        return darkness_score, {
            "mean_L":        mean_L,
            "median_L":      median_L,
            "dark_ratio":    dark_ratio,
            "mid_dark_ratio": mid_dark_ratio,
            "darkness_score": darkness_score,
        }
    return darkness_score


def compute_colorfulness(img, debug=False):
    B, G, R = cv2.split(img.astype("float"))
    rg       = np.abs(R - G)
    yb       = np.abs(0.5 * (R + G) - B)
    std_rg   = np.std(rg)
    std_yb   = np.std(yb)
    mean_rg  = np.mean(rg)
    mean_yb  = np.mean(yb)
    colorfulness = (
        np.sqrt(std_rg**2 + std_yb**2)
        + 0.3 * np.sqrt(mean_rg**2 + mean_yb**2)
    )

    if debug:
        return float(colorfulness), {
            "std_rg": float(std_rg),
            "std_yb": float(std_yb),
            "mean_rg": float(mean_rg),
            "mean_yb": float(mean_yb),
            "colorfulness": float(colorfulness),
        }
    return float(colorfulness)


def detect_day_night(img, threshold=DAY_NIGHT_THRESHOLD, debug=False):
    if debug:
        color_score, colorfulness_debug = compute_colorfulness(img, debug=True)
    else:
        color_score = compute_colorfulness(img)

    label = "night" if color_score < threshold else "day"

    if debug:
        return label, color_score, {
            **colorfulness_debug,
            "threshold": threshold,
            "label": label,
        }
    return label, color_score


def is_very_dark(img, threshold=VERY_DARK_THRESHOLD, debug=False):
    """
    Detect whether a nighttime image is very dark and needs GAN enhancement.
    Uses median-based darkness score which is robust to bright IR/floodlight
    patches in otherwise dark night scenes.
    """
    if debug:
        darkness_score, darkness_debug = compute_darkness_score(img, debug=True)
    else:
        darkness_score = compute_darkness_score(img)

    is_dark = darkness_score > threshold

    if debug:
        return is_dark, darkness_score, {
            **darkness_debug,
            "threshold": threshold,
            "is_dark": is_dark,
        }
    return is_dark, darkness_score