import cv2
import numpy as np


def enhance_gamma_clahe(img, gamma=2.0):
    """
    Gamma lift + CLAHE — applied to very dark images before registration
    and segmentation. Improves LoFTR matching and SegFormer performance
    in low-light conditions.

    Parameters
    ----------
    img   : BGR image (np.ndarray)
    gamma : gamma value > 1 lifts dark regions (default 2.0)
    """
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in range(256)], dtype=np.uint8)
    img = cv2.LUT(img, table)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def denoise(img, params=None):
    """
    Non-local means denoising with configurable parameters.

    Parameters
    ----------
    img    : BGR image (np.ndarray)
    params : dict with keys h, hColor, templateWindowSize, searchWindowSize.
             Pass DENOISE_PARAMS["day"] or DENOISE_PARAMS["night"] from config.
             Defaults to day parameters if None.
    """
    if params is None:
        params = {
            "h": 7,
            "hColor": 7,
            "templateWindowSize": 7,
            "searchWindowSize": 21,
        }
    return cv2.fastNlMeansDenoisingColored(
        img,
        None,
        h=params["h"],
        hColor=params["hColor"],
        templateWindowSize=params["templateWindowSize"],
        searchWindowSize=params["searchWindowSize"],
    )


def largest_component(mask, right_fraction=0.4):
    """
    Keep only the largest connected component whose centroid
    is in the right portion of the image (x > width * right_fraction).
    Water in this scene always appears on the right side.

    Falls back to global largest if no component has centroid on the right.

    Parameters
    ----------
    mask            : uint8 binary mask (0/255)
    right_fraction  : x threshold as fraction of image width (default 0.5)

    Returns
    -------
    clean : uint8 binary mask with only the selected component (0/255)
    """
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if n_labels <= 1:
        return np.zeros_like(mask)

    img_w = mask.shape[1]
    x_min = img_w * right_fraction

    # Find largest component whose centroid is on the right side
    best_label = None
    best_area  = 0
    for lbl in range(1, n_labels):
        cx   = centroids[lbl][0]
        area = stats[lbl, cv2.CC_STAT_AREA]
        if cx >= x_min and area > best_area:
            best_area  = area
            best_label = lbl

    # Fallback: global largest (no right-side component found)
    if best_label is None:
        best_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def extract_edge(mask):
    """
    Extract the water surface edge contour from a binary mask.

    Parameters
    ----------
    mask : uint8 binary mask (0/255)

    Returns
    -------
    contour : np.ndarray of shape (N, 2), dtype int32 — (x, y) edge points,
              or empty array if no contour found.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.empty((0, 2), dtype=np.int32)
    largest = max(contours, key=cv2.contourArea)
    return largest[:, 0, :]  # (N, 2)