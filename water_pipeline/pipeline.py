import cv2
import numpy as np

from water_pipeline.utils import (
    enhance_gamma_clahe,
    denoise,
    largest_component,
    extract_edge,
)
from water_pipeline.preprocess.registration import register_image
from water_pipeline.preprocess.daynight import is_very_dark
from water_pipeline.segmentation.deep_seg import segment_water_deep
from water_pipeline.geometry.ruler_intersection import process_mask
from water_pipeline.quality import (
    PipelineQualityError,
    check_registration,
    check_segmentation,
    check_overflow,
    check_geometry,
)
from water_pipeline.config import (
    ALL_CALIBRATION_POINTS,
    REF_PATH, REF_DARK_PATH,
    ROI, DENOISE_PARAMS,
    REG_COMBINED_THRESHOLD,
    REG_W_DY, REG_W_SCALE, REG_W_PERSP,
    REG_MAX_ROTATION_DEG, REG_MIN_MATCHES,
    SEG_MIN_COVERAGE,
    GEO_MAX_STD, GEO_MIN_RULERS,
    OVERFLOW_LEVEL
)


def get_water_level(img, ref=None, ref_dark=None, model=None,
                    debug=False, raise_on_failure=True):
    """
    Full pipeline: image → water level.

    Parameters
    ----------
    img              : BGR image (np.ndarray)
    ref              : normal reference image (loads from REF_PATH if None)
    ref_dark         : dark reference image (loads from REF_DARK_PATH if None)
    model            : SegFormer model (required)
    debug            : False (default/production) — returns (level, gate_summary)
                       True  (test scripts)       — returns (level, full_debug_dict)
    raise_on_failure : True  → raise PipelineQualityError on gate failure
                       False → return (None, info) instead

    Returns
    -------
    debug=False : (level: float | None, info: dict)
        level is OVERFLOW_LEVEL (35.0) if overflow detected — not a hard fail.
        info keys: reg_passed, seg_passed, seg_flagged, overflow_passed,
                   geo_passed, fail_stage, fail_reason
    debug=True  : (level: float | None, dbg: dict)
        dbg keys: all of the above + intermediate images and metrics
    """
    # ── Gate summary ──────────────────────────────────────────────────────────
    info = dict(
        reg_passed      = True,
        seg_passed      = True,
        seg_flagged     = False,
        overflow_passed = True,
        geo_passed      = True,
        fail_stage      = None,
        fail_reason     = None,
    )
    dbg = info if not debug else {}

    def _fail(stage, reason):
        info["fail_stage"]  = stage
        info["fail_reason"] = reason
        key = f"{stage}_passed" if f"{stage}_passed" in info else f"{stage[:3]}_passed"
        info[key] = False
        if debug:
            dbg.update(info)
        if raise_on_failure:
            raise PipelineQualityError(stage, reason, info)
        return (None, dbg if debug else info)

    # ── 0. Input validation ───────────────────────────────────────────────────
    if img is None:
        raise ValueError("Input image is None — cv2.imread likely failed.")

    if model is None:
        raise ValueError(
            "SegFormer model required. "
            "Pass model= or load with load_deep_model()."
        )

    # ── 1. Darkness check → preprocess + select reference ────────────────────
    very_dark, darkness_score, dark_dbg = is_very_dark(img, debug=True)

    if very_dark:
        img_ready = enhance_gamma_clahe(cv2.GaussianBlur(img, (5, 5), 0))
        if ref_dark is None:
            ref_dark = cv2.imread(REF_DARK_PATH)
            if ref_dark is None:
                raise FileNotFoundError(
                    f"Dark reference not found at '{REF_DARK_PATH}'."
                )
        ref_to_use = enhance_gamma_clahe(cv2.GaussianBlur(ref_dark, (5, 5), 0))
    else:
        img_ready = img
        if ref is None:
            ref = cv2.imread(REF_PATH)
            if ref is None:
                raise FileNotFoundError(
                    f"Reference not found at '{REF_PATH}'."
                )
        ref_to_use = ref

    if debug:
        dbg["very_dark"]      = bool(very_dark)
        dbg["darkness_score"] = float(darkness_score)
        dbg["ref_used"]       = "ref_dark" if very_dark else "ref"
        dbg["img_ready"]      = img_ready

    # ── 2. Registration ───────────────────────────────────────────────────────
    img_aligned, reg_debug = register_image(img_ready, ref_to_use, debug=debug)

    if debug:
        dbg["registration"] = reg_debug

    # ── 2b. Registration quality gate ────────────────────────────────────────
    _, reg_fail, reg_metrics = check_registration(
        reg_debug,
        combined_threshold = REG_COMBINED_THRESHOLD,
        w_dy               = REG_W_DY,
        w_scale            = REG_W_SCALE,
        w_persp            = REG_W_PERSP,
        max_rotation_deg   = REG_MAX_ROTATION_DEG,
        min_matches        = REG_MIN_MATCHES,
        raise_on_failure   = False,
    )
    if debug:
        dbg["registration"]["quality"] = reg_metrics

    if reg_fail:
        info["reg_passed"] = False
        return _fail("registration", reg_fail)

    # ── 3. Denoise for segmentation (after registration) ─────────────────────
    denoise_key = "night" if very_dark else "day"
    img_for_seg = denoise(img_aligned, params=DENOISE_PARAMS[denoise_key])
    if debug:
        dbg["img_for_seg"] = img_for_seg

    # ── 4. Segmentation (SegFormer) ───────────────────────────────────────────
    if debug:
        mask, seg_internals = segment_water_deep(img_for_seg, model, debug=True)
        dbg["segmentation"] = {"method": "deep", **seg_internals}
    else:
        mask = segment_water_deep(img_for_seg, model)

    # ── 4b. Segmentation quality gate ────────────────────────────────────────
    _, seg_fail, seg_metrics = check_segmentation(
        mask,
        roi              = ROI,
        min_coverage     = SEG_MIN_COVERAGE,
        raise_on_failure = False,
    )
    if debug:
        dbg.setdefault("segmentation", {})["quality"] = seg_metrics

    if seg_fail:
        info["seg_passed"] = False
        return _fail("segmentation", seg_fail)

    # ── 5. Largest component ──────────────────────────────────────────────────
    mask_clean = largest_component(mask)
    if debug:
        dbg["mask_raw"]   = mask
        dbg["mask_clean"] = mask_clean
        dbg["edge"]       = extract_edge(mask_clean)

    # ── 5b. Overflow check ────────────────────────────────────────────────────
    _, overflow_fail, overflow_metrics = check_overflow(
        mask_clean,
        roi              = ROI,
        raise_on_failure = False,
    )
    if debug:
        dbg.setdefault("segmentation", {})["overflow"] = overflow_metrics

    if overflow_fail:
        info["overflow_passed"] = False
        if debug:
            dbg.update(info)
        return (OVERFLOW_LEVEL, dbg if debug else info)

    # ── 6. Geometry + water level ─────────────────────────────────────────────
    geo_result  = process_mask(mask_clean, ALL_CALIBRATION_POINTS, debug=debug)
    level       = geo_result["water_level"]
    seg_flagged = geo_result.get("seg_flagged", False)
    smoothness  = geo_result.get("smoothness")

    info["seg_flagged"] = seg_flagged

    if debug:
        dbg["seg_flagged"] = seg_flagged
        dbg["smoothness"]  = smoothness
        dbg["geometry"]    = geo_result.get("debug", {})

    # ── 6b. Geometry quality gate ─────────────────────────────────────────────
    _, geo_fail, geo_metrics = check_geometry(
        geo_result,
        min_rulers       = GEO_MIN_RULERS,
        max_std          = GEO_MAX_STD,
        raise_on_failure = False,
    )
    if debug:
        dbg["geometry"]["quality"] = geo_metrics

    if geo_fail:
        info["geo_passed"] = False
        return _fail("geometry", geo_fail)

    # ── 7. Return ─────────────────────────────────────────────────────────────
    if debug:
        dbg.update(info)
        dbg["water_level"]     = level
        dbg["geometry_result"] = {
            k: v for k, v in geo_result.items()
            if k not in ("debug", "_d_from_H", "_H_from_d", "_tick_center_from_d")
        }
        return level, dbg

    return level, info