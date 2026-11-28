"""
test.py  —  Complete Dataset 4 testing pipeline using the frozen GMM + MRF model.

Outputs saved under outputs/testing_kidney_dataset_4/:
  original_images/
  foreground_probability/
  background_probability/
  initial_gmm_masks/
  mrf_masks/
  postprocessed_masks/
  final_boundaries/
  boundary_overlays/
  comparisons/
  quality_reports/
  logs/
  testing_summary.json

Run:
    python test.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import pickle
import time
import traceback
import cv2
import numpy as np
from skimage.morphology import skeletonize

from src.config import (
    MODEL_DIR, OUT_TEST, TEST_DATASET,
    GMM_THRESHOLD, MRF_BETA, MRF_N_SWEEPS,
    QC_SMALL_AREA_PCT, QC_LARGE_AREA_PCT, QC_LOW_PROB_MEAN, QC_LOW_PROB_MAX,
)
from src.data import load_test_frame_paths, load_image, load_mask_raw, get_boundary_pixels
from src.predict import predict_full
from src.metrics import boundary_metrics, compute_probability_stats
from src.visualize import (
    ensure_test_output_dirs, save_frame_outputs,
    generate_all_frames_contact_sheet, generate_representative_contact_sheet,
    save_quality_reports,
)


def _run_legacy_on_frame(image: np.ndarray, legacy_gmm) -> dict:
    """Reproduce the exact legacy HSV + 101px closing pipeline for Section 15 comparison."""
    t0 = time.time()
    H, W = image.shape[:2]
    pre = cv2.bilateralFilter(image, d=9, sigmaColor=75.0, sigmaSpace=75.0)
    lab = cv2.cvtColor(pre, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    pre = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    gray_f = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    valid = gray_f.flatten() >= 0.10
    hsv = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] /= 180.0
    hsv[:, :, 1] /= 255.0
    feat = hsv[:, :, :2].reshape(H * W, 2).astype(np.float32)

    feat_v = feat[valid]
    bg_sel = feat_v[:, 1] < 0.35
    if bg_sel.sum() > 500:
        sh_s = legacy_gmm.mu_bg[1] - float(np.median(feat_v[bg_sel, 1]))
        sh_h = legacy_gmm.mu_bg[0] - float(np.median(feat_v[bg_sel, 0]))
        feat_n = feat.copy()
        feat_n[:, 0] = np.clip(feat[:, 0] + sh_h, 0, 1)
        feat_n[:, 1] = np.clip(feat[:, 1] + sh_s, 0, 1)
    else:
        feat_n = feat.copy()

    proba = legacy_gmm.predict_proba(feat_n)
    proba[~valid] = 0.0
    pmap = proba.reshape(H, W)

    raw = (pmap >= 0.90).astype(np.uint8)
    raw_n_lab, _, _, _ = cv2.connectedComponentsWithStats(raw, 8)
    if raw.sum() == 0:
        return dict(
            pmap=pmap, init_mask=raw * 255, post_mask=raw * 255, bnd=raw * 255,
            n_comp_raw=0, fg_area=0, bnd_px=0, elapsed=time.time() - t0,
        )

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
    merged = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k_close)
    n_lab, lmap, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
    if n_lab <= 1:
        return dict(
            pmap=pmap, init_mask=raw * 255, post_mask=np.zeros((H, W), np.uint8),
            bnd=np.zeros((H, W), np.uint8), n_comp_raw=raw_n_lab - 1,
            fg_area=0, bnd_px=0, elapsed=time.time() - t0,
        )
    best_id = max(range(1, n_lab), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    region = (lmap == best_id).astype(np.uint8)
    ker_bnd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    boundary = region - cv2.erode(region, ker_bnd)
    blurred = cv2.GaussianBlur(boundary.astype(np.float32) * 255.0, (19, 19), 3)
    boundary = (blurred >= blurred.max() * 0.2).astype(np.uint8)
    skel = skeletonize(boundary.astype(bool)).astype(np.uint8) if boundary.max() > 0 else boundary
    if skel.max() > 0:
        skel = cv2.dilate(skel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    bnd_img = (skel > 0).astype(np.uint8) * 255
    return dict(
        pmap=pmap,
        init_mask=(raw * 255).astype(np.uint8),
        post_mask=(region * 255).astype(np.uint8),
        bnd=bnd_img,
        n_comp_raw=max(0, raw_n_lab - 1),
        fg_area=int(region.sum()),
        bnd_px=int((bnd_img > 0).sum()),
        elapsed=time.time() - t0,
    )


def main():
    t_start = time.time()
    print("=" * 68)
    print(f"  Kidney GMM+MRF — FULL TESTING PIPELINE ({TEST_DATASET})")
    print("=" * 68)

    dirs = ensure_test_output_dirs()
    log_path = os.path.join(dirs["logs"], "testing.log")

    def log_msg(msg: str):
        print(msg)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"Testing started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ── 1. Load frozen trained model ──────────────────────────────────────
    pkl_path = os.path.join(MODEL_DIR, "gmm_model.pkl")
    if not os.path.isfile(pkl_path):
        log_msg(f"ERROR: Saved model missing at {pkl_path}. Run train.py first.")
        return
    with open(pkl_path, "rb") as f:
        gmm = pickle.load(f)
    log_msg(f"[1/4] Loaded frozen model: {pkl_path}")
    log_msg(f"      Feature mode={gmm.feature_mode}, n_features={gmm.n_features}, "
            f"FG_comps={gmm.n_fg}, BG_comps={gmm.n_bg}, thr={GMM_THRESHOLD}, "
            f"MRF_beta={MRF_BETA}, MRF_sweeps={MRF_N_SWEEPS}")

    # ── 2. Discover all testing images ────────────────────────────────────
    test_entries = load_test_frame_paths()
    log_msg(f"[2/4] Discovered {len(test_entries)} frames in {TEST_DATASET}/left_frames")

    qc_records = []
    prob_records = []
    eval_records = []
    stage_records = []
    failed_frames = []

    # ── 3. Process every testing frame individually ───────────────────────
    log_msg("[3/4] Running frame-by-frame GMM + MRF inference ...")
    for idx, (name, img_path, msk_path) in enumerate(test_entries):
        tf0 = time.time()
        try:
            img = load_image(img_path)
            H, W = img.shape[:2]
            pred = predict_full(img, gmm, thr=GMM_THRESHOLD, beta=MRF_BETA, n_sweeps=MRF_N_SWEEPS)
            elapsed = time.time() - tf0

            # Probability statistics
            p_stats = compute_probability_stats(pred["proba_fg"], pred["valid_mask"])
            p_stats["filename"] = name
            prob_records.append(p_stats)

            # Before vs After MRF stage metrics
            init_area = int((pred["initial_mask"] > 0).sum())
            mrf_area = int((pred["mrf_mask"] > 0).sum())
            post_area = int((pred["post_mask"] > 0).sum())
            init_n_comp = max(0, cv2.connectedComponents(pred["initial_mask"])[0] - 1)
            mrf_n_comp = max(0, cv2.connectedComponents(pred["mrf_mask"])[0] - 1)
            e0 = pred["energy_history"][0] if pred["energy_history"] else 0.0
            e_end = pred["energy_history"][-1] if pred["energy_history"] else 0.0

            stage_records.append({
                "filename": name,
                "initial_gmm_area_px": init_area,
                "mrf_area_px": mrf_area,
                "post_area_px": post_area,
                "initial_gmm_components": init_n_comp,
                "mrf_components": mrf_n_comp,
                "kept_components": pred["n_kept_components"],
                "mrf_energy_init": round(float(e0), 2),
                "mrf_energy_final": round(float(e_end), 2),
                "mrf_energy_drop": round(float(e0 - e_end), 2),
            })

            # Partial-boundary evaluation if GT exists (for reporting only, never tuning)
            m = None
            if msk_path is not None:
                msk_raw = load_mask_raw(msk_path)
                gt_arc = get_boundary_pixels(msk_raw)
                m = boundary_metrics(pred["boundary_img"], gt_arc)
                m["name"] = name
                eval_records.append(m)

            # Quality control flags
            valid_px = max(int(pred["valid_mask"].sum()), 1)
            fg_area_pct = 100.0 * post_area / valid_px
            bnd_px = int((pred["boundary_img"] > 0).sum())

            empty_pred = (post_area == 0 or bnd_px == 0)
            small_pred = (not empty_pred) and (fg_area_pct < QC_SMALL_AREA_PCT)
            large_pred = fg_area_pct > QC_LARGE_AREA_PCT
            low_prob = (p_stats["prob_mean"] < QC_LOW_PROB_MEAN) or (p_stats["prob_max"] < QC_LOW_PROB_MAX)

            reasons = []
            if empty_pred: reasons.append("empty_prediction")
            if small_pred: reasons.append("suspiciously_small")
            if large_pred: reasons.append("suspiciously_large")
            if low_prob: reasons.append("low_fg_probability")
            needs_review = len(reasons) > 0

            qc_records.append({
                "filename": name,
                "width": W,
                "height": H,
                "prob_mean": p_stats["prob_mean"],
                "prob_max": p_stats["prob_max"],
                "predicted_fg_area_px": post_area,
                "fg_area_pct": round(fg_area_pct, 3),
                "n_raw_components": pred["n_raw_components"],
                "largest_component_area_px": pred["largest_comp_area_full"],
                "n_kept_components": pred["n_kept_components"],
                "boundary_px": bnd_px,
                "duration_sec": round(elapsed, 3),
                "empty_prediction": empty_pred,
                "suspiciously_small": small_pred,
                "suspiciously_large": large_pred,
                "low_fg_probability": low_prob,
                "needs_review": needs_review,
                "review_reasons": ";".join(reasons) if reasons else "ok",
                "processing_error": "",
            })

            # Save all 8 outputs + side-by-side comparison
            save_frame_outputs(dirs, name, img, pred, metrics=m)

            if (idx + 1) % 20 == 0 or (idx + 1) == len(test_entries):
                mean_f1_so_far = np.mean([r["f1"] for r in eval_records]) if eval_records else 0.0
                log_msg(f"  [{idx+1:3d}/{len(test_entries)}]  "
                        f"mean_area={np.mean([q['fg_area_pct'] for q in qc_records]):.1f}%  "
                        f"mean_partial_F1={mean_f1_so_far:.4f}  "
                        f"review_flagged={sum(1 for q in qc_records if q['needs_review'])}")

        except Exception as exc:
            elapsed = time.time() - tf0
            err_msg = f"{type(exc).__name__}: {exc}"
            failed_frames.append({"filename": name, "error": err_msg, "traceback": traceback.format_exc()})
            qc_records.append({
                "filename": name, "width": 0, "height": 0,
                "prob_mean": 0.0, "prob_max": 0.0,
                "predicted_fg_area_px": 0, "fg_area_pct": 0.0,
                "n_raw_components": 0, "largest_component_area_px": 0,
                "n_kept_components": 0, "boundary_px": 0,
                "duration_sec": round(elapsed, 3),
                "empty_prediction": True, "suspiciously_small": False,
                "suspiciously_large": False, "low_fg_probability": True,
                "needs_review": True, "review_reasons": f"error:{err_msg}",
                "processing_error": err_msg,
            })
            log_msg(f"  ERROR on {name}: {err_msg}")

    # ── 4. Reports, contact sheets & Old-vs-Corrected comparison ──────────
    log_msg("\n[4/4] Generating quality reports, contact sheets & Old-vs-Corrected comparison ...")
    qc_summary = save_quality_reports(dirs, qc_records, prob_records, eval_records, stage_records)

    all_sheet = generate_all_frames_contact_sheet(dirs, [q for q in qc_records if not q["processing_error"]])
    rep_names = ["frame000.png", "frame025.png", "frame050.png", "frame075.png", "frame099.png"]
    rep_avail = [r for r in rep_names if any(q["filename"] == r and not q["processing_error"] for q in qc_records)]
    rep_sheet = generate_representative_contact_sheet(dirs, rep_avail)

    # Old vs Corrected comparison (Section 15) on representative frames
    legacy_pkl = os.path.join(MODEL_DIR, "gmm_model_legacy.pkl")
    old_vs_new_rows = []
    if os.path.isfile(legacy_pkl) and rep_avail:
        with open(legacy_pkl, "rb") as f:
            legacy_gmm = pickle.load(f)
        comp_panels = []
        for rname in rep_avail:
            img_path = [p for n, p, _ in test_entries if n == rname][0]
            msk_path = [m for n, _, m in test_entries if n == rname][0]
            img = load_image(img_path)
            gt_arc = get_boundary_pixels(load_mask_raw(msk_path)) if msk_path else None

            old_res = _run_legacy_on_frame(img, legacy_gmm)
            t_new0 = time.time()
            new_res = predict_full(img, gmm, thr=GMM_THRESHOLD, beta=MRF_BETA, n_sweeps=MRF_N_SWEEPS)
            t_new = time.time() - t_new0

            old_m = boundary_metrics(old_res["bnd"], gt_arc) if gt_arc is not None else {}
            new_m = boundary_metrics(new_res["boundary_img"], gt_arc) if gt_arc is not None else {}

            old_vs_new_rows.append({
                "filename": rname,
                "old_prob_mean": round(float(old_res["pmap"].mean()), 4),
                "new_prob_mean": round(float(new_res["proba_fg"][new_res["valid_mask"]].mean()), 4),
                "old_init_comp": old_res["n_comp_raw"],
                "new_mrf_comp": max(0, cv2.connectedComponents(new_res["mrf_mask"])[0] - 1),
                "old_fg_area_px": old_res["fg_area"],
                "new_fg_area_px": int((new_res["post_mask"] > 0).sum()),
                "old_bnd_px": old_res["bnd_px"],
                "new_bnd_px": int((new_res["boundary_img"] > 0).sum()),
                "old_f1": old_m.get("f1", 0.0),
                "new_f1": new_m.get("f1", 0.0),
                "old_time_s": round(old_res["elapsed"], 3),
                "new_time_s": round(t_new, 3),
            })

            # Visual montage row: [Orig | Old Prob | Old Bnd | New Prob | New Bnd]
            cw, ch = 320, 180
            p0 = cv2.resize(img, (cw, ch))
            p1 = cv2.applyColorMap(cv2.resize((old_res["pmap"] * 255).astype(np.uint8), (cw, ch)), cv2.COLORMAP_JET)
            p2 = cv2.cvtColor(cv2.resize(old_res["bnd"], (cw, ch), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            p3 = cv2.applyColorMap(cv2.resize((new_res["proba_fg"] * 255).astype(np.uint8), (cw, ch)), cv2.COLORMAP_JET)
            p4 = cv2.cvtColor(cv2.resize(new_res["boundary_img"], (cw, ch), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            row = np.hstack([p0, p1, p2, p3, p4])
            bar = np.zeros((24, row.shape[1], 3), dtype=np.uint8)
            cv2.putText(
                bar,
                f"{rname} | Old F1={old_m.get('f1',0):.3f} bnd={old_res['bnd_px']}px | "
                f"Corrected F1={new_m.get('f1',0):.3f} bnd={int((new_res['boundary_img']>0).sum())}px",
                (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA,
            )
            comp_panels.append(np.vstack([row, bar]))

        import pandas as pd
        pd.DataFrame(old_vs_new_rows).to_csv(
            os.path.join(dirs["quality_reports"], "old_vs_corrected_comparison.csv"), index=False
        )
        cv2.imwrite(
            os.path.join(dirs["quality_reports"], "old_vs_corrected_representative.png"),
            np.vstack(comp_panels),
        )

    # Testing summary JSON
    partial_summary = {}
    if eval_records:
        partial_summary = {
            "note": "Partial open-arc boundary evaluation only (GT masks do not represent filled regions).",
            "mean_precision": round(float(np.mean([r["precision"] for r in eval_records])), 4),
            "mean_recall": round(float(np.mean([r["recall"] for r in eval_records])), 4),
            "mean_f1": round(float(np.mean([r["f1"] for r in eval_records])), 4),
            "mean_error_pct": round(float(np.mean([r["error_pct"] for r in eval_records])), 2),
            "median_f1": round(float(np.median([r["f1"] for r in eval_records])), 4),
            "best_f1": round(float(np.max([r["f1"] for r in eval_records])), 4),
        }

    mrf_summary = {
        "mean_initial_components": round(float(np.mean([s["initial_gmm_components"] for s in stage_records])), 2),
        "mean_mrf_components": round(float(np.mean([s["mrf_components"] for s in stage_records])), 2),
        "mean_energy_drop": round(float(np.mean([s["mrf_energy_drop"] for s in stage_records])), 2),
    }

    summary = {
        "test_dataset": TEST_DATASET,
        "frozen_model_checkpoint": pkl_path,
        "discovered_frames": len(test_entries),
        "processed_successfully": len(test_entries) - len(failed_frames),
        "failed_frames": failed_frames,
        "total_duration_sec": round(time.time() - t_start, 2),
        "qc_summary": qc_summary,
        "mrf_stage_summary": mrf_summary,
        "partial_boundary_evaluation": partial_summary,
        "old_vs_corrected_representative": old_vs_new_rows,
        "contact_sheets": {
            "all_frames": all_sheet,
            "representative": rep_sheet,
        },
    }
    summary_path = os.path.join(OUT_TEST, "testing_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log_msg(f"\n  Summary JSON  -> {summary_path}")
    log_msg(f"  Contact sheet -> {all_sheet}")
    log_msg(f"  Total time    : {time.time() - t_start:.1f}s")
    log_msg("=" * 68)
    log_msg("  DATASET 4 TESTING COMPLETE")
    log_msg("=" * 68)


if __name__ == "__main__":
    main()
