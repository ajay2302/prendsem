"""
preprocess.py  —  Preprocessing, FOV masking, and 8D feature extraction.

Feature representation (FEATURE_MODE = "sym_rad_8d"):
  1. L_norm   : Per-image robust MAD-normalized CIE L* luminance
  2. a_norm   : Per-image robust MAD-normalized CIE a* (red-green)
  3. b_norm   : Per-image robust MAD-normalized CIE b* (yellow-blue)
  4. a_raw    : Unnormalized CIE a* in [-1, 1] (separates pink tissue from grey tools)
  5. S_raw    : HSV saturation in [0, 1] (rejects desaturated instruments/highlights)
  6. tex_norm : Per-image robust MAD-normalized local luminance std (smoothness cue)
  7. loc_r    : Normalized vertical coordinate within active endoscope FOV [-1, 1]
  8. rad      : Left-right symmetric radial distance from FOV center

Note on earlier HSV Hue+Saturation pipeline:
  Linearly averaging OpenCV Hue [0, 180] suffered from red wraparound around 0/180
  and domain lighting shifts. CIE Lab + HSV-S + robust per-image MAD normalization
  eliminates circular hue wraparound and handles illumination shift without touching
  any test-set statistics globally.
"""

import cv2
import numpy as np
from src.config import (
    WORK_W, WORK_H,
    BILATERAL_D, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE,
    FOV_GRAY_THRESH, FOV_ERODE_KERNEL, FOV_BOTTOM_CROP,
    TEX_BLUR_KERNEL, TEX_BLUR_SIGMA, ROBUST_Z_CLIP,
)


def get_valid_fov_mask(image: np.ndarray) -> np.ndarray:
    """
    Identify the active endoscope field-of-view (True = valid in-body pixel).
    Excludes the outer black padding and bottom UI bar without punching dark-shadow
    holes inside tissue.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    nonblack = (gray > FOV_GRAY_THRESH).astype(np.uint8)
    n_lab, lmap, stats, _ = cv2.connectedComponentsWithStats(nonblack, 8)
    if n_lab <= 1:
        fov = np.ones((H, W), dtype=bool)
    else:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fov = (lmap == best)
        if FOV_ERODE_KERNEL > 1:
            ker = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (FOV_ERODE_KERNEL, FOV_ERODE_KERNEL)
            )
            fov = cv2.erode(fov.astype(np.uint8), ker).astype(bool)
    fov[int(H * FOV_BOTTOM_CROP):, :] = False
    if fov.sum() == 0:
        fov = np.ones((H, W), dtype=bool)
    return fov


def preprocess(image: np.ndarray, target_size=(WORK_W, WORK_H)) -> np.ndarray:
    """Resize to working resolution and apply edge-preserving bilateral filtering."""
    if target_size is not None and (image.shape[1], image.shape[0]) != target_size:
        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    else:
        resized = image
    return cv2.bilateralFilter(
        resized,
        d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )


def _robust_z(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-image median/MAD z-score over valid FOV pixels, scaled to [-1, 1]."""
    vals = arr[valid]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826 + 1e-3
    return np.clip((arr - med) / mad, -ROBUST_Z_CLIP, ROBUST_Z_CLIP) / ROBUST_Z_CLIP


def extract_features(image_full: np.ndarray, return_channels: bool = False):
    """
    Extract 8D feature map at working resolution (WORK_H, WORK_W, 8).

    Returns:
      feat_flat : (WORK_H * WORK_W, 8) float32
      valid_flat: (WORK_H * WORK_W,) bool
      pre_img   : (WORK_H, WORK_W, 3) BGR uint8 preprocessed working image
      (optional) channels dict for training sample filtering
    """
    pre = preprocess(image_full, target_size=(WORK_W, WORK_H))
    lab = cv2.cvtColor(pre, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV).astype(np.float32)

    L = lab[:, :, 0] / 255.0
    a = (lab[:, :, 1] - 128.0) / 128.0
    b = (lab[:, :, 2] - 128.0) / 128.0
    S = hsv[:, :, 1] / 255.0

    L_blur = cv2.GaussianBlur(L, (TEX_BLUR_KERNEL, TEX_BLUR_KERNEL), TEX_BLUR_SIGMA)
    tex = np.sqrt(
        np.maximum(
            cv2.GaussianBlur((L - L_blur) ** 2, (TEX_BLUR_KERNEL, TEX_BLUR_KERNEL), TEX_BLUR_SIGMA),
            0.0,
        )
    )

    img_work = cv2.resize(image_full, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
    valid = get_valid_fov_mask(img_work)
    ys, xs = np.where(valid)
    r0, r1 = int(ys.min()), int(ys.max())
    c0, c1 = int(xs.min()), int(xs.max())

    rr, cc = np.mgrid[0:WORK_H, 0:WORK_W].astype(np.float32)
    loc_r = (rr - (r0 + r1) * 0.5) / (max(r1 - r0, 1) * 0.5)
    loc_c = (cc - (c0 + c1) * 0.5) / (max(c1 - c0, 1) * 0.5)
    rad = np.sqrt(loc_r ** 2 + loc_c ** 2)

    L_norm = _robust_z(L, valid)
    a_norm = _robust_z(a, valid)
    b_norm = _robust_z(b, valid)
    tex_norm = _robust_z(tex, valid)

    feat_map = np.stack(
        [L_norm, a_norm, b_norm, a, S, tex_norm, loc_r, rad],
        axis=-1,
    ).astype(np.float32)

    feat_flat = feat_map.reshape(WORK_H * WORK_W, 8)
    valid_flat = valid.reshape(WORK_H * WORK_W)

    if return_channels:
        channels = {
            "L": L, "a": a, "b": b, "S": S,
            "chroma": np.sqrt(a ** 2 + b ** 2),
            "valid": valid,
            "feat_map": feat_map,
        }
        return feat_flat, valid_flat, pre, channels

    return feat_flat, valid_flat, pre
