
import cv2
import torch
import kornia as K
import kornia.feature as KF
import numpy as np
from water_pipeline.config import IMAGE_SIZE, INPAINT_ROIS

'''device = torch.device("cuda" if torch.cuda.is_available() else "cpu")'''
device = torch.device("cpu") 
matcher = KF.LoFTR(pretrained="outdoor").to(device)
matcher.eval()


def inpaint_rois(img, rois, pad=5, radius=7):
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    for x, y, w, h in rois:
        y1 = max(0, y - pad)
        y2 = min(img.shape[0], y + h + pad)
        x1 = max(0, x - pad)
        x2 = min(img.shape[1], x + w + pad)
        mask[y1:y2, x1:x2] = 255
    result = cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)
    return result


def to_loftr_tensor(img):
    """
    Convert BGR image to LoFTR-compatible grayscale tensor.
    No blur or CLAHE here — preprocessing is done upstream in pipeline.
    """
    img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    tensor = torch.from_numpy(gray).float() / 255.0
    tensor = tensor.unsqueeze(0).unsqueeze(0)
    return tensor.to(device)


def loftr_register(img_ref, img, debug=False):
    h, w = img_ref.shape[:2]
    img_orig = img.copy()
    img_ref_resized = cv2.resize(img_ref, IMAGE_SIZE)
    img_resized     = cv2.resize(img, IMAGE_SIZE)
    timg1 = to_loftr_tensor(img_ref_resized)
    timg2 = to_loftr_tensor(img_resized)

    with torch.no_grad():
        input_dict = {
            "image0": timg1,
            "image1": timg2,
        }
        correspondences = matcher(input_dict)

    mkpts0 = correspondences["keypoints0"].cpu().numpy()
    mkpts1 = correspondences["keypoints1"].cpu().numpy()
    n_matches_total = len(mkpts0)

    if n_matches_total < 20:
        return img_orig, {
            "n_matches_total":    n_matches_total,
            "n_matches_filtered": 0,
            "failure_reason":     "insufficient total matches (<20)",
            "mkpts0":             mkpts0,
            "mkpts1":             mkpts1,
            "H_scaled":           None,
            "warped":             None,
        }

    valid = mkpts0[:, 0] < w * 0.3
    mkpts0_f = mkpts0[valid]
    mkpts1_f = mkpts1[valid]
    n_matches_filtered = len(mkpts0_f)

    if n_matches_filtered < 10:
        return img_orig, {
            "n_matches_total":    n_matches_total,
            "n_matches_filtered": n_matches_filtered,
            "failure_reason":     "insufficient filtered matches (<10)",
            "mkpts0":             mkpts0,
            "mkpts1":             mkpts1,
            "H_scaled":           None,
            "warped":             None,
        }

    H, mask = cv2.findHomography(mkpts1_f, mkpts0_f, cv2.RANSAC, 5.0)
    if H is None:
        return img_orig, {
            "n_matches_total":    n_matches_total,
            "n_matches_filtered": n_matches_filtered,
            "failure_reason":     "findHomography failed",
            "mkpts0":             mkpts0,
            "mkpts1":             mkpts1,
            "H_scaled":           None,
            "warped":             None,
        }

    sx = w / IMAGE_SIZE[0]
    sy = h / IMAGE_SIZE[1]
    S = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]])
    H_scaled = S @ H @ np.linalg.inv(S)
    warped = cv2.warpPerspective(img_orig, H_scaled, (w, h))

    reg_dict = {
        "n_matches_total":    n_matches_total,
        "n_matches_filtered": n_matches_filtered,
        "failure_reason":     None,
        "mkpts0":             mkpts0,
        "mkpts1":             mkpts1,
        "H_scaled":           H_scaled,
        "warped":             warped if debug else None,  # skip image in production
    }
    return warped, reg_dict


def register_image(img, ref, rois=INPAINT_ROIS, debug=False):
    """
    Always returns (aligned, reg_dict).
    reg_dict always contains H_scaled, mkpts0, mkpts1 for quality gate.
    reg_dict["warped"] is only populated when debug=True — omitted in production
    to avoid storing a full image in memory.
    """
    if rois is not None:
        img = inpaint_rois(img, rois)
        ref = inpaint_rois(ref, rois)

    aligned, reg_dict = loftr_register(ref, img, debug=debug)
    if debug:
        reg_dict["img_inpainted"] = img
        reg_dict["ref_inpainted"] = ref
    return aligned, reg_dict