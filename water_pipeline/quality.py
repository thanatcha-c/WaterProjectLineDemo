import numpy as np


class PipelineQualityError(Exception):
    """Raised when a pipeline stage fails its quality gate."""
    def __init__(self, stage: str, reason: str, metrics: dict = None):
        self.stage   = stage
        self.reason  = reason
        self.metrics = metrics or {}
        super().__init__(f"[{stage}] {reason} | metrics={self.metrics}")


# ── Registration gate ─────────────────────────────────────────────────────────

def _filter_left_region(mkpts0, mkpts1, image_width, left_fraction=0.3):
    """Keep only matches in the left region used to fit the homography."""
    if mkpts0 is None or mkpts1 is None:
        return mkpts0, mkpts1
    valid = mkpts0[:, 0] < image_width * left_fraction
    return mkpts0[valid], mkpts1[valid]


def _compute_reg_metrics(H, mkpts0, mkpts1, image_width):
    """
    Extract dy_std, scale_change, persp_max from H and keypoints.
    All computed on left 30% only — the region H was fit on.
    Returns None if H is None or too few matches.
    """
    if H is None or mkpts0 is None:
        return None
    mkpts0_l, mkpts1_l = _filter_left_region(mkpts0, mkpts1, image_width)
    if len(mkpts0_l) < 4:
        return None
    dy_std    = float(np.std(mkpts0_l[:, 1] - mkpts1_l[:, 1]))
    H_n       = H / H[2, 2]
    scale     = float(np.sqrt(abs(np.linalg.det(H_n[:2, :2]))))
    persp_h   = float(H_n[2, 0])
    persp_v   = float(H_n[2, 1])
    persp_max = max(abs(persp_h), abs(persp_v))
    return dict(
        dy_std       = dy_std,
        scale        = scale,
        scale_change = abs(scale - 1.0),
        persp_max    = persp_max,
        angle_deg    = float(abs(np.degrees(np.arctan2(H_n[1, 0], H_n[0, 0])))),
        n_left       = len(mkpts0_l),
    )


def check_registration(reg_debug: dict,
                        combined_threshold: float,
                        w_dy:    float,
                        w_scale: float,
                        w_persp: float,
                        max_rotation_deg: float = 10.0,
                        min_matches:      int   = 150,
                        image_width:      int   = 1280,
                        raise_on_failure: bool  = True):
    """
    Registration quality gate using combined anomaly score.

    score = (dy_std * w_dy)² + (scale_change * w_scale)² + (persp_max * w_persp)²

    Also enforces two hard limits before the score check:
    - min_matches : too few matches → H is unreliable regardless of score
    - max_rotation_deg : physically impossible rotation → reject immediately

    Parameters tuned from 369-image labeled dataset (recall=0.917, precision=0.786).
    """
    from water_pipeline.config import IMAGE_SIZE
    img_w = IMAGE_SIZE[0]

    metrics = {
        "n_matches":    reg_debug.get("n_matches_total", 0),
        "dy_std":       None,
        "scale_change": None,
        "persp_max":    None,
        "angle_deg":    None,
        "score":        None,
        "passed":       False,
    }

    # ── Hard limit 1: H must exist ────────────────────────────────────────────
    H = reg_debug.get("H_scaled")
    if H is None:
        reason = reg_debug.get("failure_reason", "homography is None")
        if raise_on_failure:
            raise PipelineQualityError("registration", reason, metrics)
        return None, reason, metrics

    # ── Hard limit 2: minimum matches ─────────────────────────────────────────
    n_total = reg_debug.get("n_matches_total", 0)
    if n_total < min_matches:
        reason = f"too few matches ({n_total} < {min_matches})"
        if raise_on_failure:
            raise PipelineQualityError("registration", reason, metrics)
        return None, reason, metrics

    # ── Compute metrics ───────────────────────────────────────────────────────
    mkpts0 = reg_debug.get("mkpts0")
    mkpts1 = reg_debug.get("mkpts1")
    m = _compute_reg_metrics(H, mkpts0, mkpts1, img_w)

    if m is None:
        reason = "too few left-region matches to compute metrics"
        if raise_on_failure:
            raise PipelineQualityError("registration", reason, metrics)
        return None, reason, metrics

    metrics.update(m)

    # ── Hard limit 3: rotation ────────────────────────────────────────────────
    if m["angle_deg"] > max_rotation_deg:
        reason = f"implausible rotation ({m['angle_deg']:.1f}° > {max_rotation_deg}°)"
        if raise_on_failure:
            raise PipelineQualityError("registration", reason, metrics)
        return None, reason, metrics

    # ── Combined score ────────────────────────────────────────────────────────
    score = ((m["dy_std"]       * w_dy)    ** 2 +
             (m["scale_change"] * w_scale) ** 2 +
             (m["persp_max"]    * w_persp) ** 2)
    metrics["score"] = score

    if score > combined_threshold:
        reason = (f"combined score too high ({score:.3f} > {combined_threshold}) "
                  f"[dy={m['dy_std']:.1f} scale={m['scale']:.3f} "
                  f"persp={m['persp_max']:.2e}]")
        if raise_on_failure:
            raise PipelineQualityError("registration", reason, metrics)
        return None, reason, metrics

    metrics["passed"] = True
    return metrics, None, metrics


# ── Segmentation gate ─────────────────────────────────────────────────────────

def check_segmentation(mask: np.ndarray,
                        roi: tuple,
                        min_coverage: float,
                        raise_on_failure: bool = True):
    """
    Validate water segmentation mask quality.

    Checks
    ------
    Coverage only — mask not too small within ROI.
    No upper bound: water can legitimately fill the entire ROI.
    Compactness removed: largest_component() is called before this gate.
    Boundary smoothness moved to process_mask as soft flag.

    Returns
    -------
    metrics : dict
    """
    x, y, w, h = roi
    roi_mask = mask[y:y + h, x:x + w]
    coverage = int(np.sum(roi_mask > 0)) / (w * h)

    metrics = {"coverage": coverage, "passed": False}

    if coverage < min_coverage:
        reason = f"water coverage too low ({coverage:.3f} < {min_coverage})"
        if raise_on_failure:
            raise PipelineQualityError("segmentation", reason, metrics)
        return None, reason, metrics

    metrics["passed"] = True
    return metrics, None, metrics


# ── Geometry gate ─────────────────────────────────────────────────────────────

def check_geometry(geo_result: dict,
                   min_rulers: int,
                   max_std: float,
                   raise_on_failure: bool = True):
    """
    Validate water level geometry result.

    Checks
    ------
    1. At least min_rulers produced a valid reading.
    2. Std across rulers < max_std metres.

    Returns
    -------
    metrics : dict
    """
    readings = geo_result.get("readings", [])
    std      = geo_result.get("std", 0.0) or 0.0
    level    = geo_result.get("water_level")

    metrics = {
        "n_rulers": len(readings),
        "std":      std,
        "level":    level,
        "passed":   False,
    }

    if len(readings) < min_rulers:
        reason = f"only {len(readings)} ruler(s) produced a reading (min={min_rulers})"
        if raise_on_failure:
            raise PipelineQualityError("geometry", reason, metrics)
        return None, reason, metrics

    if std > max_std:
        reason = f"ruler std too high ({std:.3f}m > {max_std}m) — check calibration"
        if raise_on_failure:
            raise PipelineQualityError("geometry", reason, metrics)
        return None, reason, metrics

    metrics["passed"] = True
    return metrics, None, metrics

# ── Overflow gate ─────────────────────────────────────────────────────────────

def check_overflow(mask: np.ndarray,
                   roi: tuple,
                   min_coverage: float = 0.9,
                   raise_on_failure: bool = True):
    """
    Detect overflow by checking if water mask fills the top-left triangle of ROI.

    Triangle is defined in ROI-unit space (ROI = 4.5×4.5 units):
      vertices: (0,0), (2,0), (0,3)  →  width=2, height=3 units
      hypotenuse: top-right to bottom-left
      pixel inside if: x/tri_w + y/tri_h <= 1.0

    Parameters
    ----------
    mask         : binary mask same coordinate space as ROI
    roi          : (x, y, w, h) in pixels
    min_coverage : fraction of triangle pixels that must be water to flag overflow

    Returns
    -------
    metrics : dict  with keys coverage, triangle_pixels, passed
    """
    x0, y0, roi_w, roi_h = roi

    unit  = roi_w / 4.5
    tri_w = int(round(2 * unit))
    tri_h = int(round(3 * unit))

    patch = mask[y0:y0 + tri_h, x0:x0 + tri_w]

    metrics = {"coverage": 0.0, "triangle_pixels": 0, "passed": False}

    if patch.size == 0:
        reason = "overflow patch is empty — check ROI bounds"
        if raise_on_failure:
            raise PipelineQualityError("overflow", reason, metrics)
        return None, reason, metrics

    ys, xs = np.meshgrid(
        np.arange(patch.shape[0]),
        np.arange(patch.shape[1]),
        indexing="ij",
    )
    triangle = (xs / tri_w + ys / tri_h) <= 1.0
    triangle_pixels = int(triangle.sum())

    metrics["triangle_pixels"] = triangle_pixels

    if triangle_pixels == 0:
        reason = "triangle mask is empty — check ROI/unit calculation"
        if raise_on_failure:
            raise PipelineQualityError("overflow", reason, metrics)
        return None, reason, metrics

    coverage = float((patch[triangle] > 0).sum() / triangle_pixels)
    metrics["coverage"] = coverage

    if coverage >= min_coverage:
        reason = f"overflow detected (coverage={coverage:.3f} >= {min_coverage})"
        if raise_on_failure:
            raise PipelineQualityError("overflow", reason, metrics)
        return None, reason, metrics

    metrics["passed"] = True
    return metrics, None, metrics