"""
predict.py  —  Full GMM + MRF inference, post-processing, and boundary extraction.

Pipeline per image (preserving exact original dimensions H x W):
  1. Extract 8D features at working resolution (480x270) + active FOV mask
  2. Compute DualGMM posterior P(FG|x) and P(BG|x) on valid FOV pixels
  3. Generate initial GMM binary mask (P_fg >= GMM_THRESHOLD)
  4. Apply edge-aware 4-connected MRF via checkerboard ICM
  5. Post-process: gentle morphological open/close + area/confidence/centrality
     component selection + internal specular/clip hole filling
  6. Upsample cleanly to original image dimensions (H, W) and smooth mask edge
  7. Extract inner anatomical boundary: Boundary = M - Erode(M)
"""

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from src.config import (
    WORK_W, WORK_H,
    GMM_THRESHOLD, MRF_BETA, MRF_N_SWEEPS,
    MORPH_OPEN_SIZE, MORPH_CLOSE_SIZE,
    MIN_COMP_AREA_WORK, MAX_COMPONENTS,
    ADJ_COMP_MIN_SCORE, ADJ_COMP_MIN_AREA, ADJ_COMP_MIN_PROB, ADJ_COMP_MAX_DIST,
    SMOOTH_BLUR_KSIZE, SMOOTH_BLUR_SIGMA, BOUNDARY_ERODE_K,
)
from src.preprocess import extract_features
from src.mrf import apply_mrf_icm


def _postprocess_components(mrf_mask: np.ndarray, pmap: np.ndarray) -> tuple:
    """
    Filter noise, select primary confident central kidney component (plus optional
    immediately adjacent clipped lobe), and fill internal specular/clip holes.
    Returns (post_mask_work, n_raw_components, largest_raw_area, n_kept_components).
    """
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_OPEN_SIZE, MORPH_OPEN_SIZE))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_CLOSE_SIZE, MORPH_CLOSE_SIZE))

    cleaned = cv2.morphologyEx(mrf_mask, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    n_lab, lmap, stats, centroids = cv2.connectedComponentsWithStats(cleaned, 8)
    if n_lab <= 1:
        return np.zeros_like(mrf_mask), 0, 0, 0

    raw_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_lab)]
    n_raw_comps = len(raw_areas)
    largest_raw_area = max(raw_areas)

    cands = []
    for cid in range(1, n_lab):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < MIN_COMP_AREA_WORK:
            continue
        cmask = (lmap == cid)
        mean_p = float(pmap[cmask].mean())
        cx_c, cy_c = centroids[cid]
        r_dist = (cy_c / WORK_H - 0.52) ** 2 + (cx_c / WORK_W - 0.50) ** 2
        score = area * (mean_p ** 2) * float(np.exp(-1.5 * r_dist))
        cands.append((score, cid, area, mean_p))

    if not cands:
        return np.zeros_like(mrf_mask), n_raw_comps, largest_raw_area, 0

    cands.sort(reverse=True)
    primary_sc, primary_id, _, _ = cands[0]
    selected = (lmap == primary_id).astype(np.uint8)
    n_kept = 1

    if MAX_COMPONENTS >= 2 and len(cands) > 1:
        k_adj = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * ADJ_COMP_MAX_DIST + 1, 2 * ADJ_COMP_MAX_DIST + 1)
        )
        primary_halo = cv2.dilate(selected, k_adj) > 0
        for sc, cid, area, mean_p in cands[1:MAX_COMPONENTS]:
            if (
                sc >= ADJ_COMP_MIN_SCORE * primary_sc
                and area >= ADJ_COMP_MIN_AREA
                and mean_p >= ADJ_COMP_MIN_PROB
            ):
                cand_mask = (lmap == cid)
                if np.any(primary_halo & cand_mask):
                    selected[cand_mask] = 1
                    n_kept += 1

    selected = binary_fill_holes(selected > 0).astype(np.uint8)
    return selected, n_raw_comps, largest_raw_area, n_kept


def predict_full(
    image: np.ndarray,
    gmm,
    thr: float = GMM_THRESHOLD,
    beta: float = MRF_BETA,
    n_sweeps: int = MRF_N_SWEEPS,
) -> dict:
    """
    Run full GMM + MRF segmentation and inner boundary extraction on a single image.

    Returns dict with full-resolution (H, W) arrays and diagnostics:
      proba_fg         : (H, W) float32 in [0, 1]
      proba_bg         : (H, W) float32 in [0, 1]
      valid_mask       : (H, W) bool
      initial_mask     : (H, W) uint8 {0, 255}
      mrf_mask         : (H, W) uint8 {0, 255}
      post_mask        : (H, W) uint8 {0, 255}
      boundary_img     : (H, W) uint8 {0, 255}
      energy_history   : list of float
      n_raw_components : int
      largest_comp_area_full : int
      n_kept_components: int
    """
    H, W = image.shape[:2]
    feat_flat, valid_flat, pre_img = extract_features(image, return_channels=False)
    valid_work = valid_flat.reshape(WORK_H, WORK_W)

    p_fg_v, p_bg_v, _, _ = gmm.predict_proba_both(feat_flat[valid_flat])
    pmap_fg_w = np.zeros((WORK_H, WORK_W), dtype=np.float32)
    pmap_bg_w = np.ones((WORK_H, WORK_W), dtype=np.float32)
    pmap_fg_w[valid_work] = p_fg_v
    pmap_bg_w[valid_work] = p_bg_v

    init_w = ((pmap_fg_w >= thr) & valid_work).astype(np.uint8)
    mrf_w, energy_history = apply_mrf_icm(
        pmap_fg_w, pre_img, valid_work, beta=beta, n_sweeps=n_sweeps, thr=thr
    )
    post_w, n_raw_comps, largest_area_w, n_kept = _postprocess_components(mrf_w, pmap_fg_w)

    # Upsample maps cleanly back to exact original image dimensions
    proba_fg_full = cv2.resize(pmap_fg_w, (W, H), interpolation=cv2.INTER_LINEAR)
    proba_bg_full = cv2.resize(pmap_bg_w, (W, H), interpolation=cv2.INTER_LINEAR)
    valid_full = cv2.resize(valid_work.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    proba_fg_full[~valid_full] = 0.0
    proba_bg_full[~valid_full] = 1.0

    init_full = cv2.resize(init_w, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.uint8) * 255
    mrf_full = cv2.resize(mrf_w, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.uint8) * 255

    if post_w.max() > 0:
        post_up = cv2.resize(post_w, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        blurred = cv2.GaussianBlur(post_up, (SMOOTH_BLUR_KSIZE, SMOOTH_BLUR_KSIZE), SMOOTH_BLUR_SIGMA)
        post_bin = (blurred >= 0.5).astype(np.uint8)
        post_bin[~valid_full] = 0
        # Remove any tiny droplets pinched off by Gaussian smoothing
        nl_f, lm_f, st_f, _ = cv2.connectedComponentsWithStats(post_bin, 8)
        if nl_f > 1:
            scale_area = (W * H) // (WORK_W * WORK_H)
            min_full_area = MIN_COMP_AREA_WORK * scale_area
            kept_f = np.zeros_like(post_bin)
            best_f = 1 + int(np.argmax(st_f[1:, cv2.CC_STAT_AREA]))
            kept_f[lm_f == best_f] = 1
            for cid in range(1, nl_f):
                if cid != best_f and int(st_f[cid, cv2.CC_STAT_AREA]) >= min_full_area:
                    kept_f[lm_f == cid] = 1
            post_bin = kept_f
        if post_bin.max() > 0:
            ker_erode = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (BOUNDARY_ERODE_K, BOUNDARY_ERODE_K)
            )
            bnd_bin = post_bin - cv2.erode(post_bin, ker_erode)
        else:
            bnd_bin = np.zeros((H, W), dtype=np.uint8)
    else:
        post_bin = np.zeros((H, W), dtype=np.uint8)
        bnd_bin = np.zeros((H, W), dtype=np.uint8)

    scale_area = (W * H) // (WORK_W * WORK_H)
    return {
        "proba_fg": proba_fg_full,
        "proba_bg": proba_bg_full,
        "valid_mask": valid_full,
        "initial_mask": init_full,
        "mrf_mask": mrf_full,
        "post_mask": (post_bin * 255).astype(np.uint8),
        "boundary_img": (bnd_bin * 255).astype(np.uint8),
        "energy_history": energy_history,
        "n_raw_components": n_raw_comps,
        "largest_comp_area_full": int(largest_area_w * scale_area),
        "n_kept_components": n_kept,
    }


def predict_boundary(image: np.ndarray, gmm) -> tuple:
    """Backward-compatible helper returning (boundary_img, proba_fg)."""
    res = predict_full(image, gmm)
    return res["boundary_img"], res["proba_fg"]
