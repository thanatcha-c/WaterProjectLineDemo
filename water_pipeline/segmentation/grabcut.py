
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from water_pipeline.config import ROI, BLOCK_SIZE


def compute_water_score(gray, norm, debug=False):
    h, w = gray.shape
    block = 16
    homo_map = np.zeros((h, w), dtype=np.float32)
    for i in range(0, h - block, block):
        for j in range(0, w - block, block):
            win = gray[i:i + block, j:j + block]
            glcm = graycomatrix(
                win,
                distances=[1],
                angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                levels=256,
                symmetric=True,
                normed=True,
            )
            homo = graycoprops(glcm, "homogeneity").mean()
            homo_map[i:i + block, j:j + block] = homo

    #blur = cv2.GaussianBlur(norm, (5, 5), 0)
    edges = cv2.Canny(norm, 40, 120)

    edge_map = np.zeros((h, w), dtype=np.float32)
    for i in range(0, h - block, block):
        for j in range(0, w - block, block):
            e = edges[i:i + block, j:j + block]
            density = np.sum(e > 0) / (block * block)
            edge_map[i:i + block, j:j + block] = density

    homo_norm = cv2.normalize(homo_map, None, 0, 1, cv2.NORM_MINMAX)
    edge_norm_raw = cv2.normalize(edge_map, None, 0, 1, cv2.NORM_MINMAX)
    edge_norm = 1 - edge_norm_raw
    water_score = 0.55 * homo_norm + 0.45 * edge_norm

    if debug:
        return water_score, {
            "homo_map": homo_map,
            "edge_map": edge_map,
            "homo_norm": homo_norm,
            "edge_norm": edge_norm,
            "water_score": water_score,
        }
    return water_score


def segment_water_grabcut(img, roi=ROI, debug=False):
    """
    Water segmentation using texture + edge prior + GrabCut.
    Returns full image mask (uint8 0/255).
    """
    x, y, w, h = roi
    img_roi = img[y:y + h, x:x + w]
    gray = cv2.cvtColor(img_roi, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)
    blur_bg = cv2.GaussianBlur(gray, (31, 31), 0)
    norm = cv2.divide(eq, blur_bg, scale=255)

    if debug:
        water_score, water_score_debug = compute_water_score(gray, norm, debug=True)
    else:
        water_score = compute_water_score(gray, norm)

    threshold = np.clip(np.percentile(water_score, 70), 0.65, 0.9)
    candidate_water = water_score > threshold

    if np.any(candidate_water) and np.any(~candidate_water):
        grab_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        grab_mask[candidate_water] = cv2.GC_PR_FGD
        grab_mask_init = grab_mask.copy()

        lab = cv2.cvtColor(img_roi, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.GaussianBlur(l, (3, 3), 0)
        clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        lab_clahe = cv2.merge((l, a, b))
        img_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)

        cv2.grabCut(
            img_clahe,
            grab_mask,
            None,
            bgdModel,
            fgdModel,
            5,
            cv2.GC_INIT_WITH_MASK,
        )

        roi_mask = np.where(
            (grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD),
            255, 0,
        ).astype(np.uint8)

    else:
        grab_mask_init = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        roi_mask = np.zeros((h, w), dtype=np.uint8)

    full_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    full_mask[y:y + h, x:x + w] = roi_mask

    if debug:
        return full_mask, {
            **water_score_debug,
            "threshold": threshold,
            "candidate_water": candidate_water,
            "grab_mask_init": grab_mask_init,
            "roi_mask": roi_mask,
            "full_mask": full_mask,
        }
    return full_mask