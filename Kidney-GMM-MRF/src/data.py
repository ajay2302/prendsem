"""
data.py  —  Dataset loading and open-arc sample reconstruction.

Verified ground-truth mappings (mappings.json + Datasets 1-3 inspection):
  - 255 = Kidney boundary (thin partial open arc, NOT a filled region)
  - 10  = Instrument occlusion
  - 20  = Other occlusion
  - 0   = Unannotated (contains BOTH kidney interior and non-kidney background)

Because 0-valued pixels include the unannotated kidney interior, we NEVER treat
all 0-valued pixels as confirmed background. Instead, reconstruct_training_samples()
extracts:
  - Foreground (kidney interior): pixels along inward rays from the 255 arc toward
    the arc centroid, filtered to tissue chromaticity/luminance (excluding tools/glints).
  - Background (non-kidney): pixels along outward rays away from the centroid,
    explicit occlusion masks (10, 20), clear non-tissue pixels, and far exterior.
"""

import os
import cv2
import numpy as np
from src.config import (
    DATA_ROOT, TRAIN_DATASETS, TEST_DATASET,
    WORK_W, WORK_H, KIDNEY_VAL, OCCLUSION_VALS,
    SAMPLE_FG_FRACS, SAMPLE_BG_STEPS,
    MIN_ARC_PIXELS_WORK, MIN_ARC_MED_RADIUS,
    MIN_DIST_FROM_ARC_FG, MIN_DIST_FROM_ARC_BG, FAR_EXTERIOR_MULT,
    FG_TISSUE_A_MIN, FG_TISSUE_S_MIN, FG_TISSUE_CHROMA_MIN,
    FG_TISSUE_L_MIN, FG_TISSUE_L_MAX,
    MAX_FG_PER_IMAGE, MAX_BG_PER_IMAGE, RANDOM_STATE,
)


def load_image(path: str) -> np.ndarray:
    """Load a BGR uint8 image. Raises FileNotFoundError if missing."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return img


def load_mask_raw(path: str) -> np.ndarray:
    """Load grayscale GT mask. Returns (H, W) uint8."""
    msk = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if msk is None:
        raise FileNotFoundError(f"Cannot load mask: {path}")
    return msk


def get_boundary_pixels(mask_raw: np.ndarray) -> np.ndarray:
    """Return binary (H, W) uint8 of raw GT boundary arc pixels (value=255 -> 1)."""
    return (mask_raw == KIDNEY_VAL).astype(np.uint8)


def list_frames(dataset_name: str, folder: str = "left_frames") -> list:
    """Return sorted list of (image_path, mask_path) for one dataset."""
    img_dir = os.path.join(DATA_ROOT, dataset_name, folder)
    msk_dir = os.path.join(DATA_ROOT, dataset_name, "ground_truth")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Missing image directory: {img_dir}")
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    return [
        (os.path.join(img_dir, f), os.path.join(msk_dir, f))
        for f in files
    ]


def reconstruct_training_samples(
    channels: dict,
    mask_raw: np.ndarray,
    rng: np.random.RandomState = None,
):
    """
    Reconstruct reliable foreground (kidney interior) and confirmed background
    samples on the working grid from an open boundary arc annotation.
    Returns (fg_samples, bg_samples) or (None, None) if arc is missing/degenerate.
    """
    if rng is None:
        rng = np.random.RandomState(RANDOM_STATE)

    msk = cv2.resize(mask_raw, (WORK_W, WORK_H), interpolation=cv2.INTER_NEAREST)
    H, W = msk.shape
    arc = (msk == KIDNEY_VAL)
    if int(arc.sum()) < MIN_ARC_PIXELS_WORK:
        return None, None

    valid = channels["valid"]
    feat = channels["feat_map"]
    L, a, S, chroma = channels["L"], channels["a"], channels["S"], channels["chroma"]

    is_tissue = (
        valid
        & (a > FG_TISSUE_A_MIN)
        & (S > FG_TISSUE_S_MIN)
        & (chroma > FG_TISSUE_CHROMA_MIN)
        & (L > FG_TISSUE_L_MIN)
        & (L < FG_TISSUE_L_MAX)
    )

    ys, xs = np.where(arc)
    cy, cx = float(ys.mean()), float(xs.mean())
    dy, dx = cy - ys, cx - xs
    dist_c = np.sqrt(dy ** 2 + dx ** 2)
    if float(np.median(dist_c)) < MIN_ARC_MED_RADIUS:
        return None, None

    dist_arc = cv2.distanceTransform((~arc).astype(np.uint8), cv2.DIST_L2, 5)
    fg_pts, bg_pts = [], []

    # Inward kidney interior rays
    for frac in SAMPLE_FG_FRACS:
        iy = np.clip(np.round(ys + frac * dy).astype(int), 0, H - 1)
        ix = np.clip(np.round(xs + frac * dx).astype(int), 0, W - 1)
        ok = is_tissue[iy, ix] & (dist_arc[iy, ix] >= MIN_DIST_FROM_ARC_FG) & (msk[iy, ix] == 0)
        if ok.sum() > 0:
            fg_pts.append(feat[iy[ok], ix[ok]])

    # Outward background rays
    norm = dist_c + 1e-6
    for step in SAMPLE_BG_STEPS:
        oy = np.clip(np.round(ys - step * dy / norm).astype(int), 0, H - 1)
        ox = np.clip(np.round(xs - step * dx / norm).astype(int), 0, W - 1)
        ok = valid[oy, ox] & (dist_arc[oy, ox] >= MIN_DIST_FROM_ARC_BG)
        if ok.sum() > 0:
            bg_pts.append(feat[oy[ok], ox[ok]])

    # Explicit occlusion labels (10 = instrument, 20 = other)
    occ = valid & np.isin(msk, OCCLUSION_VALS)
    if occ.sum() > 5:
        bg_pts.append(feat[occ])

    # Clear non-tissue pixels (metallic tools, white clips, specular glints)
    non_tissue = valid & ((a < 0.08) | (S < 0.13) | (L > 0.88)) & (msk == 0)
    if non_tissue.sum() > 50:
        n_pick = min(int(non_tissue.sum()), 400)
        idx = rng.choice(int(non_tissue.sum()), n_pick, replace=False)
        bg_pts.append(feat[non_tissue][idx])

    # Far exterior outside 1.15 * 90th-percentile arc radius
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    r_from_c = np.sqrt((rr - cy) ** 2 + (cc - cx) ** 2)
    max_r = float(np.percentile(dist_c, 90))
    far_out = valid & (r_from_c > max_r * FAR_EXTERIOR_MULT) & (dist_arc >= 6.0) & (msk == 0)
    if far_out.sum() > 50:
        n_pick = min(int(far_out.sum()), 400)
        idx = rng.choice(int(far_out.sum()), n_pick, replace=False)
        bg_pts.append(feat[far_out][idx])

    if not fg_pts or not bg_pts:
        return None, None

    fg = np.vstack(fg_pts)
    bg = np.vstack(bg_pts)
    if len(fg) > MAX_FG_PER_IMAGE:
        fg = fg[rng.choice(len(fg), MAX_FG_PER_IMAGE, replace=False)]
    if len(bg) > MAX_BG_PER_IMAGE:
        bg = bg[rng.choice(len(bg), MAX_BG_PER_IMAGE, replace=False)]
    return fg.astype(np.float32), bg.astype(np.float32)


def load_training_frame_paths(datasets=None) -> list:
    """Return list of (dataset_name, frame_name, img_path, msk_path) for training datasets only."""
    if datasets is None:
        datasets = TRAIN_DATASETS
    entries = []
    for ds in datasets:
        for img_path, msk_path in list_frames(ds):
            entries.append((ds, os.path.basename(img_path), img_path, msk_path))
    return entries


def load_test_frame_paths() -> list:
    """Discover all valid testing image paths in TEST_DATASET (Dataset 4)."""
    img_dir = os.path.join(DATA_ROOT, TEST_DATASET, "left_frames")
    msk_dir = os.path.join(DATA_ROOT, TEST_DATASET, "ground_truth")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Missing test image directory: {img_dir}")
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    entries = []
    for f in files:
        img_path = os.path.join(img_dir, f)
        msk_path = os.path.join(msk_dir, f)
        entries.append((f, img_path, msk_path if os.path.isfile(msk_path) else None))
    return entries
