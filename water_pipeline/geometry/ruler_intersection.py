import cv2
import numpy as np
from scipy.interpolate import interp1d


# ── Internal helpers ──────────────────────────────────────────────────────────

def _build_ruler(calibration_points):
    """
    Build all geometric model components for a single ruler.

    Ruler geometry (this quarry):
      - v_parallel points downward along the ruler
      - d increases as you move down (lower in the image)
      - d_min → top of ruler → H high (e.g. 33m)
      - d_max → bottom of ruler → H low (e.g. 4m)

    We extrapolate d_max further down to H_LOW = 1m so that crossings
    are found even when water is lower than the lowest calibration point.

    Parameters
    ----------
    calibration_points : list of (pixel_x, pixel_y, real_height)
    """
    X     = np.array([p[0] for p in calibration_points], dtype=float)
    Y     = np.array([p[1] for p in calibration_points], dtype=float)
    H_cal = np.array([p[2] for p in calibration_points], dtype=float)

    A_mat = np.vstack([X, np.ones(len(X))]).T
    a, b  = np.linalg.lstsq(A_mat, Y, rcond=None)[0]

    norm       = np.sqrt(1 + a**2)
    v_parallel = np.array([1.0, a]) / norm
    v_perp     = np.array([-a, 1.0]) / norm

    x0, y0, _ = calibration_points[0]
    x_base     = (x0 + a * (y0 - b)) / (1 + a**2)
    y_base     = a * x_base + b
    P0         = np.array([x_base, y_base])

    D_values = np.array([
        np.dot(v_parallel, (np.array([x, y]) - P0))
        for x, y, _ in calibration_points
    ])

    d_min = D_values.min()   # top of ruler (high H) — keep as-is

    # Extrapolate d_max downward to H_LOW=1m using perspective model
    # so crossings are found when water is below the lowest calibration point
    _H_LOW = 1.0
    M3 = np.array([
        [H_cal[i], 1.0, -H_cal[i] * D_values[i]]
        for i in range(3)
    ])
    try:
        _a, _b, _g = np.linalg.solve(M3, D_values[:3].copy())
        _denom     = _g * _H_LOW + 1
        d_max      = (max(D_values.max(), (_a * _H_LOW + _b) / _denom)
                      if abs(_denom) > 1e-9 else D_values.max())
    except np.linalg.LinAlgError:
        d_max = D_values.max()

    M                  = np.array([
        [H_cal[i], 1.0, -H_cal[i] * D_values[i]]
        for i in range(3)
    ])
    alpha, beta, gamma = np.linalg.solve(M, D_values.copy())

    perp_offsets = np.array([
        np.dot(v_perp, np.array([x, y]) -
               (P0 + np.dot(v_parallel, np.array([x, y]) - P0) * v_parallel))
        for x, y, _ in calibration_points
    ])
    perp_interp = interp1d(D_values, perp_offsets,
                           kind='linear', fill_value='extrapolate')

    return dict(
        calibration_points = calibration_points,
        v_parallel  = v_parallel,
        v_perp      = v_perp,
        P0          = P0,
        D_values    = D_values,
        d_min       = d_min,
        d_max       = d_max,
        alpha       = alpha,
        beta        = beta,
        gamma       = gamma,
        perp_interp = perp_interp,
    )


def _d_from_H(ruler, H):
    """Convert real height H → axis distance d."""
    denom = ruler['gamma'] * H + 1
    if abs(denom) < 1e-9:
        return None
    return (ruler['alpha'] * H + ruler['beta']) / denom


def _H_from_d(ruler, d):
    """Convert axis distance d → real height H (exact inverse)."""
    denom = ruler['alpha'] - ruler['gamma'] * d
    if abs(denom) < 1e-9:
        return None
    return (d - ruler['beta']) / denom


def _tick_center_from_d(ruler, d):
    """Return 2D pixel position of a tick at axis distance d."""
    return (ruler['P0']
            + d * ruler['v_parallel']
            + float(ruler['perp_interp'](d)) * ruler['v_perp'])


def _seg_intersect(p1, p2, p3, p4):
    """
    Parametric intersection of segment p1→p2 with segment p3→p4.
    Returns intersection point or None.
    """
    d1    = p2 - p1
    d2    = p4 - p3
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-10:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
    u = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / cross
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return p1 + t * d1
    return None


def _find_intersection(ruler, contour_pts, prefer_lowest=False, debug=False):
    """
    Find the geometric crossing between the water contour and this ruler axis.

    Parameters
    ----------
    prefer_lowest : bool
        False (default) — take crossing with smallest d (highest water level).
        True            — take crossing with largest d within range
                          (lowest valid water level). Used when seg_flagged=True
                          (shadow artifact suspected).
    """
    margin   = 50
    ax_start = ruler['P0'] + (ruler['d_min'] - margin) * ruler['v_parallel']
    ax_end   = ruler['P0'] + (ruler['d_max'] + margin) * ruler['v_parallel']

    crossings = []
    n = len(contour_pts)

    for i in range(n):
        p1 = contour_pts[i].astype(float)
        p2 = contour_pts[(i + 1) % n].astype(float)
        pt = _seg_intersect(p1, p2, ax_start, ax_end)
        if pt is not None:
            d = np.dot(ruler['v_parallel'], pt - ruler['P0'])
            if ruler['d_min'] <= d <= ruler['d_max']:
                crossings.append((d, pt.astype(float)))

    fallback_used = False

    if crossings:
        crossings.sort(key=lambda x: x[0])
        if prefer_lowest:
            best_d, best_pixel = crossings[-1]   # largest d = lowest H
        else:
            best_d, best_pixel = crossings[0]    # smallest d = highest H
    else:
        # Fallback: nearest contour point to axis within d range
        fallback_used = True
        perp_dists = np.array([
            abs(np.dot(ruler['v_perp'], pt.astype(float) - ruler['P0']))
            for pt in contour_pts
        ])
        near    = perp_dists < (perp_dists.min() + 20)
        pts_near = contour_pts[near]
        ds_near  = np.array([
            np.dot(ruler['v_parallel'], pt.astype(float) - ruler['P0'])
            for pt in pts_near
        ])
        in_range = (ds_near >= ruler['d_min']) & (ds_near <= ruler['d_max'])
        if not np.any(in_range):
            if debug:
                return None, None, {
                    "ax_start": ax_start, "ax_end": ax_end,
                    "crossings": [], "fallback_used": True,
                    "fallback_perp_dists": perp_dists,
                    "failure_reason": "no contour points in d range after fallback",
                }
            return None, None

        ds_in  = ds_near[in_range]
        pts_in = pts_near[in_range]
        best_idx   = np.argmax(ds_in) if prefer_lowest else np.argmin(ds_in)
        best_d     = ds_in[best_idx]
        best_pixel = pts_in[best_idx].astype(float)

        if debug:
            return best_d, best_pixel, {
                "ax_start": ax_start, "ax_end": ax_end,
                "crossings": [], "fallback_used": True,
                "fallback_perp_dists": perp_dists,
                "failure_reason": None,
            }

    if debug:
        return best_d, best_pixel, {
            "ax_start": ax_start, "ax_end": ax_end,
            "crossings": crossings,
            "fallback_used": fallback_used,
            "fallback_perp_dists": None,
            "failure_reason": None,
        }
    return best_d, best_pixel


# ── Public API ────────────────────────────────────────────────────────────────

def _boundary_smoothness(contour_pts):
    """
    Compute contour perimeter / convex hull perimeter ratio.
    Returns None if contour too small.
    """
    if contour_pts is None or len(contour_pts) < 5:
        return None
    cnt      = contour_pts.reshape(-1, 1, 2).astype(np.int32)
    perim    = cv2.arcLength(cnt, True)
    hull     = cv2.convexHull(cnt)
    hull_per = cv2.arcLength(hull, True)
    return float(perim / hull_per) if hull_per > 1 else None


def process_mask(mask, all_calibration_points, debug=False):
    """
    Compute water level from a segmentation mask using multiple rulers.

    Parameters
    ----------
    mask                  : uint8 binary mask (255=water, 0=background)
    all_calibration_points: list of list of (pixel_x, pixel_y, real_height)
    debug                 : if True, include intersection details in return

    Returns
    -------
    dict with keys:
        water_level, std, seg_flagged, smoothness,
        readings, contour, rulers,
        _d_from_H, _H_from_d, _tick_center_from_d  (helper refs),
        debug (only if debug=True)
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        result = dict(water_level=None, std=None, seg_flagged=False,
                      smoothness=None, readings=[], contour=None, rulers=[])
        if debug:
            result["debug"] = {"failure_reason": "no contours found in mask"}
        return result

    largest_contour = max(contours, key=cv2.contourArea)

    # Smooth contour slightly — does not modify mask
    epsilon     = 0.00025 * cv2.arcLength(largest_contour, True)
    approx      = cv2.approxPolyDP(largest_contour, epsilon, True)
    contour_pts = approx[:, 0, :]

    # ── Boundary smoothness flag ──────────────────────────────────────────────
    from water_pipeline.config import SEG_SMOOTHNESS_FLAG_THR
    smoothness  = _boundary_smoothness(contour_pts)
    seg_flagged = (smoothness is not None and
                   smoothness > SEG_SMOOTHNESS_FLAG_THR)

    rulers       = [_build_ruler(cp) for cp in all_calibration_points]
    readings     = []
    debug_rulers = []

    for idx, ruler in enumerate(rulers):
        if debug:
            best_d, best_pixel, isect_dbg = _find_intersection(
                ruler, contour_pts, prefer_lowest=seg_flagged, debug=True
            )
        else:
            best_d, best_pixel = _find_intersection(
                ruler, contour_pts, prefer_lowest=seg_flagged
            )

        if best_d is None:
            if debug:
                debug_rulers.append({
                    "ruler_idx": idx, "intersection": isect_dbg,
                    "H": None, "d": None,
                })
            continue

        H = _H_from_d(ruler, best_d)
        if H is None:
            if debug:
                debug_rulers.append({
                    "ruler_idx": idx, "intersection": isect_dbg,
                    "H": None, "d": float(best_d),
                    "failure_reason": "_H_from_d returned None",
                })
            continue

        readings.append(dict(
            ruler_idx = idx,
            H         = float(H),
            d         = float(best_d),
            pixel     = best_pixel,
        ))
        if debug:
            debug_rulers.append({
                "ruler_idx": idx, "intersection": isect_dbg,
                "H": float(H), "d": float(best_d),
            })

    if not readings:
        result = dict(water_level=None, std=None, seg_flagged=seg_flagged,
                      smoothness=smoothness,
                      readings=[], contour=contour_pts, rulers=rulers)
        if debug:
            result["debug"] = {
                "failure_reason": "no valid readings from any ruler",
                "rulers": debug_rulers,
            }
        return result

    H_values    = [r['H'] for r in readings]
    water_level = float(np.mean(H_values))
    std         = float(np.std(H_values))

    result = dict(
        water_level         = water_level,
        std                 = std,
        seg_flagged         = seg_flagged,
        smoothness          = smoothness,
        readings            = readings,
        contour             = contour_pts,
        rulers              = rulers,
        _d_from_H           = _d_from_H,
        _H_from_d           = _H_from_d,
        _tick_center_from_d = _tick_center_from_d,
    )
    if debug:
        result["debug"] = {"failure_reason": None, "rulers": debug_rulers}

    return result