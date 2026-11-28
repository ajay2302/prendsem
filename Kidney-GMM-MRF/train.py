"""
train.py  —  Train and validate DualGMMClassifier strictly on Datasets 1-3.

Strict split policy:
  - Training & LODO validation use ONLY kidney_dataset_1, kidney_dataset_2, kidney_dataset_3.
  - kidney_dataset_4 is NEVER loaded, sampled, normalized against, or referenced here.

Run:
    python train.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import pickle
import time
import numpy as np

from src.config import (
    MODEL_DIR, TRAIN_DATASETS, RANDOM_STATE,
    WORK_W, WORK_H, GMM_THRESHOLD, MRF_BETA, MRF_N_SWEEPS,
    FEATURE_MODE, FEATURE_NAMES,
)
from src.data import (
    load_training_frame_paths, load_image, load_mask_raw,
    get_boundary_pixels, reconstruct_training_samples,
)
from src.preprocess import extract_features
from src.gmm import DualGMMClassifier
from src.mrf import apply_mrf_icm
from src.predict import _postprocess_components
from src.metrics import boundary_metrics
from src.config import SMOOTH_BLUR_KSIZE, SMOOTH_BLUR_SIGMA, BOUNDARY_ERODE_K
import cv2
from scipy.ndimage import binary_fill_holes


def _evaluate_lodo_fold(train_ds_list, val_ds, per_ds_cache):
    """Fit DualGMM on train_ds_list and evaluate on val_ds (partial-arc metrics)."""
    fg_list, bg_list = [], []
    for ds in train_ds_list:
        for item in per_ds_cache[ds]:
            if item["fg"] is not None:
                fg_list.append(item["fg"])
                bg_list.append(item["bg"])
    gmm = DualGMMClassifier().fit(np.vstack(fg_list), np.vstack(bg_list), verbose=False)

    f1s, precs, recs = [], [], []
    for item in per_ds_cache[val_ds]:
        gt = item["gt_arc"]
        if gt.sum() == 0:
            continue
        valid = item["valid"]
        p_fg, _, _, _ = gmm.predict_proba_both(item["feat_flat"][valid.ravel()])
        pmap = np.zeros((WORK_H, WORK_W), dtype=np.float32)
        pmap[valid] = p_fg

        mrf_w, _ = apply_mrf_icm(pmap, item["pre"], valid, beta=MRF_BETA, n_sweeps=MRF_N_SWEEPS, thr=GMM_THRESHOLD)
        post_w, _, _, _ = _postprocess_components(mrf_w, pmap)
        if post_w.max() == 0:
            precs.append(0.0); recs.append(0.0); f1s.append(0.0)
            continue

        H, W = gt.shape
        post_up = cv2.resize(post_w, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        post_bin = (cv2.GaussianBlur(post_up, (SMOOTH_BLUR_KSIZE, SMOOTH_BLUR_KSIZE), SMOOTH_BLUR_SIGMA) >= 0.5).astype(np.uint8)
        if post_bin.max() == 0:
            precs.append(0.0); recs.append(0.0); f1s.append(0.0)
            continue
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BOUNDARY_ERODE_K, BOUNDARY_ERODE_K))
        bnd = post_bin - cv2.erode(post_bin, ker)
        m = boundary_metrics(bnd, gt)
        precs.append(m["precision"]); recs.append(m["recall"]); f1s.append(m["f1"])

    return {
        "val_dataset": val_ds,
        "n_frames_with_gt": len(f1s),
        "mean_precision": round(float(np.mean(precs)), 4),
        "mean_recall": round(float(np.mean(recs)), 4),
        "mean_f1": round(float(np.mean(f1s)), 4),
    }


def main():
    t0 = time.time()
    print("=" * 64)
    print("  Kidney GMM+MRF — TRAINING (STRICTLY DATASETS 1-3)")
    print("=" * 64)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── 1. Load & reconstruct samples from Datasets 1-3 ONLY ─────────────
    print("\n[1/4] Loading Datasets 1-3 & reconstructing open-arc samples ...")
    entries = load_training_frame_paths(TRAIN_DATASETS)
    rng = np.random.RandomState(RANDOM_STATE)

    per_ds_cache = {ds: [] for ds in TRAIN_DATASETS}
    fg_all, bg_all = [], []
    n_used_frames = 0

    for idx, (ds, fname, img_path, msk_path) in enumerate(entries):
        img = load_image(img_path)
        msk = load_mask_raw(msk_path)
        feat_flat, valid_flat, pre, channels = extract_features(img, return_channels=True)
        fg, bg = reconstruct_training_samples(channels, msk, rng=rng)
        if fg is not None:
            fg_all.append(fg)
            bg_all.append(bg)
            n_used_frames += 1

        # Cache every 3rd frame (100 frames total across DS1-3) for LODO validation
        if idx % 3 == 0:
            per_ds_cache[ds].append({
                "name": fname,
                "feat_flat": feat_flat,
                "valid": channels["valid"],
                "pre": pre,
                "fg": fg,
                "bg": bg,
                "gt_arc": get_boundary_pixels(msk),
            })

        if (idx + 1) % 100 == 0 or (idx + 1) == len(entries):
            print(f"  Processed {idx+1}/{len(entries)} training frames "
                  f"(valid reconstructed arcs={n_used_frames})")

    fg_mat = np.vstack(fg_all)
    bg_mat = np.vstack(bg_all)
    print(f"  Reconstructed FG samples: {len(fg_mat):,} | BG samples: {len(bg_mat):,}")

    # ── 2. Leave-One-Dataset-Out (LODO) validation on Datasets 1-3 ───────
    print("\n[2/4] Running Leave-One-Dataset-Out validation across Datasets 1-3 ...")
    lodo_results = []
    for val_ds in TRAIN_DATASETS:
        tr_ds = [d for d in TRAIN_DATASETS if d != val_ds]
        res = _evaluate_lodo_fold(tr_ds, val_ds, per_ds_cache)
        lodo_results.append(res)
        print(f"  Val={val_ds}: Prec={res['mean_precision']:.4f}  "
              f"Rec={res['mean_recall']:.4f}  Partial-Arc F1={res['mean_f1']:.4f}")
    lodo_mean_f1 = round(float(np.mean([r["mean_f1"] for r in lodo_results])), 4)
    print(f"  LODO Mean Partial-Arc F1 = {lodo_mean_f1:.4f}")

    # ── 3. Fit final frozen DualGMMClassifier on ALL Datasets 1-3 ────────
    print("\n[3/4] Fitting final DualGMMClassifier on Datasets 1-3 ...")
    gmm = DualGMMClassifier()
    gmm.fit(fg_mat, bg_mat, verbose=True)

    # Also compute training-set partial-arc check on cached DS1-3 frames
    train_f1s = []
    for ds in TRAIN_DATASETS:
        for item in per_ds_cache[ds]:
            gt = item["gt_arc"]
            if gt.sum() == 0:
                continue
            valid = item["valid"]
            p_fg, _, _, _ = gmm.predict_proba_both(item["feat_flat"][valid.ravel()])
            pmap = np.zeros((WORK_H, WORK_W), dtype=np.float32)
            pmap[valid] = p_fg
            mrf_w, _ = apply_mrf_icm(pmap, item["pre"], valid, beta=MRF_BETA, n_sweeps=MRF_N_SWEEPS, thr=GMM_THRESHOLD)
            post_w, _, _, _ = _postprocess_components(mrf_w, pmap)
            if post_w.max() == 0:
                train_f1s.append(0.0)
                continue
            H, W = gt.shape
            post_up = cv2.resize(post_w, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            post_bin = (cv2.GaussianBlur(post_up, (SMOOTH_BLUR_KSIZE, SMOOTH_BLUR_KSIZE), SMOOTH_BLUR_SIGMA) >= 0.5).astype(np.uint8)
            if post_bin.max() == 0:
                train_f1s.append(0.0)
                continue
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BOUNDARY_ERODE_K, BOUNDARY_ERODE_K))
            bnd = post_bin - cv2.erode(post_bin, ker)
            train_f1s.append(boundary_metrics(bnd, gt)["f1"])
    train_mean_f1 = round(float(np.mean(train_f1s)), 4)
    print(f"  Training-split partial-arc F1 (sample) = {train_mean_f1:.4f}")

    # ── 4. Save frozen checkpoint + config ───────────────────────────────
    print("\n[4/4] Saving frozen model checkpoint ...")
    pkl_path = os.path.join(MODEL_DIR, "gmm_model.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(gmm, f)

    state = gmm.get_state()
    state.update({
        "train_datasets": TRAIN_DATASETS,
        "heldout_test_dataset": "kidney_dataset_4 (NOT USED)",
        "total_training_frames": len(entries),
        "reconstructed_arc_frames": n_used_frames,
        "feature_mode": FEATURE_MODE,
        "feature_names": FEATURE_NAMES,
        "lodo_validation": lodo_results,
        "lodo_mean_f1": lodo_mean_f1,
        "train_sample_mean_f1": train_mean_f1,
        "mrf_beta": MRF_BETA,
        "mrf_n_sweeps": MRF_N_SWEEPS,
        "gmm_threshold": GMM_THRESHOLD,
    })
    cfg_path = os.path.join(MODEL_DIR, "model_config.json")
    with open(cfg_path, "w") as f:
        json.dump(state, f, indent=2)

    print(f"  Saved model  -> {pkl_path}")
    print(f"  Saved config -> {cfg_path}")
    print(f"  Training time: {time.time() - t0:.1f}s")
    print("=" * 64)
    print("  TRAINING COMPLETE")
    print("=" * 64)


if __name__ == "__main__":
    main()
