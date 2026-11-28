"""
visualize.py  —  Output writers, overlays, contact sheets, and quality-control reports.

Writes structured Dataset 4 outputs under outputs/testing_kidney_dataset_4/:
  - original_images/
  - foreground_probability/
  - background_probability/
  - initial_gmm_masks/
  - mrf_masks/
  - postprocessed_masks/
  - final_boundaries/
  - boundary_overlays/
  - comparisons/
  - quality_reports/
  - logs/
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import OUT_TEST, OUT_REPORT, TOLERANCE_PX


def ensure_test_output_dirs() -> dict:
    """Create and return all subdirectories under outputs/testing_kidney_dataset_4/."""
    subdirs = [
        "original_images",
        "foreground_probability",
        "background_probability",
        "initial_gmm_masks",
        "mrf_masks",
        "postprocessed_masks",
        "final_boundaries",
        "boundary_overlays",
        "comparisons",
        "quality_reports",
        "logs",
    ]
    paths = {}
    for sd in subdirs:
        p = os.path.join(OUT_TEST, sd)
        os.makedirs(p, exist_ok=True)
        paths[sd] = p
    return paths


def make_boundary_overlay(original: np.ndarray, boundary_img: np.ndarray) -> np.ndarray:
    """Overlay thin predicted boundary on original BGR image (bright green/cyan)."""
    overlay = original.copy()
    mask = boundary_img > 0
    overlay[mask] = (0, 255, 128)
    return overlay


def save_frame_outputs(
    dirs: dict,
    name: str,
    original: np.ndarray,
    pred_dict: dict,
    metrics: dict = None,
) -> np.ndarray:
    """Save all 8 per-frame artifacts + comparison panel using exact original filename."""
    H, W = original.shape[:2]

    cv2.imwrite(os.path.join(dirs["original_images"], name), original)

    fg_u8 = np.clip(pred_dict["proba_fg"] * 255.0, 0, 255).astype(np.uint8)
    bg_u8 = np.clip(pred_dict["proba_bg"] * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(dirs["foreground_probability"], name), fg_u8)
    cv2.imwrite(os.path.join(dirs["background_probability"], name), bg_u8)

    cv2.imwrite(os.path.join(dirs["initial_gmm_masks"], name), pred_dict["initial_mask"])
    cv2.imwrite(os.path.join(dirs["mrf_masks"], name), pred_dict["mrf_mask"])
    cv2.imwrite(os.path.join(dirs["postprocessed_masks"], name), pred_dict["post_mask"])
    cv2.imwrite(os.path.join(dirs["final_boundaries"], name), pred_dict["boundary_img"])

    overlay = make_boundary_overlay(original, pred_dict["boundary_img"])
    cv2.imwrite(os.path.join(dirs["boundary_overlays"], name), overlay)

    # Side-by-side comparison: [Original | Final Boundary] + bottom info bar
    bnd_bgr = cv2.cvtColor(pred_dict["boundary_img"], cv2.COLOR_GRAY2BGR)
    side = np.concatenate([original, bnd_bgr], axis=1)
    side[:, W - 1 : W + 1] = [80, 80, 80]

    area_pct = 100.0 * float((pred_dict["post_mask"] > 0).sum()) / max(int(pred_dict["valid_mask"].sum()), 1)
    bnd_px = int((pred_dict["boundary_img"] > 0).sum())
    if metrics is not None:
        txt = (
            f"{name} | FG Area: {area_pct:.1f}% | Bnd px: {bnd_px:,} | "
            f"Partial-Arc F1: {metrics['f1']:.4f} (Prec: {metrics['precision']:.4f}, Rec: {metrics['recall']:.4f}, tol={TOLERANCE_PX}px)"
        )
    else:
        txt = f"{name} | FG Area: {area_pct:.1f}% | Bnd px: {bnd_px:,}"

    bar = np.zeros((50, side.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, txt, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (220, 220, 220), 1, cv2.LINE_AA)
    side = np.vstack([side, bar])
    cv2.imwrite(os.path.join(dirs["comparisons"], name), side)
    return overlay


def generate_all_frames_contact_sheet(
    dirs: dict,
    records: list,
    out_name: str = "contact_sheet_all_frames.png",
    cols: int = 5,
    cell_w: int = 320,
    cell_h: int = 180,
) -> str:
    """
    Generate a contact sheet of ALL processed testing frames showing [Original | Final Boundary].
    """
    n = len(records)
    if n == 0:
        return ""
    rows = int(np.ceil(n / cols))
    pair_w = cell_w * 2 + 4
    pad_h = 24
    canvas = np.zeros((rows * (cell_h + pad_h), cols * pair_w, 3), dtype=np.uint8)

    for idx, rec in enumerate(records):
        r = idx // cols
        c = idx % cols
        name = rec["filename"]
        orig = cv2.imread(os.path.join(dirs["original_images"], name))
        bnd = cv2.imread(os.path.join(dirs["final_boundaries"], name), cv2.IMREAD_GRAYSCALE)
        if orig is None or bnd is None:
            continue
        orig_s = cv2.resize(orig, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        bnd_s = cv2.cvtColor(cv2.resize(bnd, (cell_w, cell_h), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        pair = np.hstack([orig_s, np.full((cell_h, 4, 3), 60, dtype=np.uint8), bnd_s])

        y0 = r * (cell_h + pad_h)
        x0 = c * pair_w
        canvas[y0 : y0 + cell_h, x0 : x0 + pair_w] = pair
        lbl = f"{name} | A={rec['fg_area_pct']:.1f}% | {'REVIEW' if rec['needs_review'] else 'OK'}"
        clr = (0, 140, 255) if rec["needs_review"] else (180, 230, 180)
        cv2.putText(canvas, lbl, (x0 + 6, y0 + cell_h + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, clr, 1, cv2.LINE_AA)

    out_path = os.path.join(dirs["quality_reports"], out_name)
    cv2.imwrite(out_path, canvas)
    return out_path


def generate_representative_contact_sheet(
    dirs: dict,
    filenames: list,
    out_name: str = "contact_sheet_representative.png",
    cell_w: int = 384,
    cell_h: int = 216,
) -> str:
    """
    Generate a 4-column contact sheet for representative frames:
      [Original | Foreground Prob Map (JET) | Post-processed Region | Final Boundary]
    """
    rows = len(filenames)
    if rows == 0:
        return ""
    pad_h = 28
    canvas = np.zeros((rows * (cell_h + pad_h), 4 * cell_w + 12, 3), dtype=np.uint8)

    for r, name in enumerate(filenames):
        orig = cv2.imread(os.path.join(dirs["original_images"], name))
        prob = cv2.imread(os.path.join(dirs["foreground_probability"], name), cv2.IMREAD_GRAYSCALE)
        post = cv2.imread(os.path.join(dirs["postprocessed_masks"], name), cv2.IMREAD_GRAYSCALE)
        bnd = cv2.imread(os.path.join(dirs["final_boundaries"], name), cv2.IMREAD_GRAYSCALE)
        if orig is None or prob is None or post is None or bnd is None:
            continue

        p_orig = cv2.resize(orig, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        p_prob = cv2.applyColorMap(cv2.resize(prob, (cell_w, cell_h), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_JET)
        p_post = cv2.cvtColor(cv2.resize(post, (cell_w, cell_h), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        p_bnd = cv2.cvtColor(cv2.resize(bnd, (cell_w, cell_h), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

        sep = np.full((cell_h, 4, 3), 60, dtype=np.uint8)
        row_img = np.hstack([p_orig, sep, p_prob, sep, p_post, sep, p_bnd])
        y0 = r * (cell_h + pad_h)
        canvas[y0 : y0 + cell_h, :] = row_img
        cv2.putText(
            canvas,
            f"{name}   |   Original   |   FG Prob Map   |   Predicted Region   |   Final Boundary",
            (8, y0 + cell_h + 19),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA,
        )

    out_path = os.path.join(dirs["quality_reports"], out_name)
    cv2.imwrite(out_path, canvas)
    return out_path


def save_quality_reports(
    dirs: dict,
    qc_records: list,
    prob_records: list,
    eval_records: list,
    stage_records: list,
) -> dict:
    """Save CSV reports, manual-review list, and summary plots into quality_reports/."""
    qdir = dirs["quality_reports"]

    qc_df = pd.DataFrame(qc_records)
    qc_df.to_csv(os.path.join(qdir, "qc_report.csv"), index=False)

    prob_df = pd.DataFrame(prob_records)
    prob_df.to_csv(os.path.join(qdir, "probability_stats.csv"), index=False)

    stage_df = pd.DataFrame(stage_records)
    stage_df.to_csv(os.path.join(qdir, "mrf_stage_comparison.csv"), index=False)

    if eval_records:
        eval_df = pd.DataFrame(eval_records).sort_values("error_pct").reset_index(drop=True)
        eval_df.to_csv(os.path.join(qdir, "partial_boundary_metrics.csv"), index=False)

    # Manual review list
    review_df = qc_df[qc_df["needs_review"]].copy()
    review_df.to_csv(os.path.join(qdir, "manual_review_frames.csv"), index=False)
    with open(os.path.join(qdir, "manual_review_frames.txt"), "w") as f:
        f.write(f"Frames requiring manual review ({len(review_df)} / {len(qc_df)}):\n")
        f.write("=" * 72 + "\n")
        for _, row in review_df.iterrows():
            f.write(f"{row['filename']:15s} | reasons={row['review_reasons']} | "
                    f"area={row['fg_area_pct']:.2f}% | prob_mean={row['prob_mean']:.4f} | "
                    f"prob_max={row['prob_max']:.4f}\n")

    # QC distribution plot
    BG = "#0d0d0d"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.patch.set_facecolor(BG)
    for ax, (col, title, clr) in zip(axes, [
        ("fg_area_pct", "Predicted FG Area %", "#44cc88"),
        ("prob_mean", "FG Prob Mean (Valid FOV)", "#4488ff"),
        ("boundary_px", "Final Boundary Pixel Count", "#ffaa00"),
    ]):
        ax.set_facecolor(BG)
        vals = qc_df[col].values
        ax.hist(vals, bins=20, color=clr, edgecolor="#111", alpha=0.9)
        ax.axvline(vals.mean(), color="white", ls="--", lw=1.5)
        ax.set_title(f"{title}\nMean={vals.mean():.3f} +/- {vals.std():.3f}", color="white", fontsize=10)
        ax.tick_params(colors="white", labelsize=8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["bottom", "left"]:
            ax.spines[sp].set_color("gray")
    fig.suptitle("Dataset 4 Testing Quality Control Distributions", color="white", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(qdir, "qc_distributions.png"), dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    return {
        "total_frames": int(len(qc_df)),
        "manual_review_count": int(len(review_df)),
        "empty_predictions": int(qc_df["empty_prediction"].sum()),
        "small_predictions": int(qc_df["suspiciously_small"].sum()),
        "large_predictions": int(qc_df["suspiciously_large"].sum()),
    }
