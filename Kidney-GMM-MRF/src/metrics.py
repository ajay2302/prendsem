"""
metrics.py  —  Partial-boundary metrics and probability-map statistics.

Note on evaluation against incomplete open boundary arcs:
  Ground-truth masks in kidney_1_4_training annotate only the visible boundary arc (255),
  NOT full filled kidney masks. Therefore we report ONLY boundary-level metrics supported
  by the reference arcs (precision, recall, F1 within TOLERANCE_PX = 10 px), and do NOT
  report full-mask Dice/IoU/specificity against incomplete annotations.
"""

import cv2
import numpy as np
from src.config import TOLERANCE_PX


def boundary_metrics(
    pred_bnd: np.ndarray,
    gt_bnd: np.ndarray,
    tol: int = TOLERANCE_PX,
) -> dict:
    """
    Compute partial-boundary precision, recall, F1, and error_pct within `tol` px.
    """
    pred = (pred_bnd > 0).astype(np.uint8)
    gt = (gt_bnd > 0).astype(np.uint8)
    pred_px = int(pred.sum())
    gt_px = int(gt.sum())

    if pred_px == 0 or gt_px == 0:
        return dict(
            precision=0.0, recall=0.0, f1=0.0,
            error_pct=100.0, pred_px=pred_px, gt_px=gt_px,
        )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gt_zone = cv2.dilate((gt * 255).astype(np.uint8), kernel)
    pred_zone = cv2.dilate((pred * 255).astype(np.uint8), kernel)

    prec = float(np.logical_and(pred > 0, gt_zone > 0).sum()) / pred_px
    rec = float(np.logical_and(gt > 0, pred_zone > 0).sum()) / gt_px
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    return dict(
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        error_pct=round(100.0 * (1.0 - f1), 2),
        pred_px=pred_px,
        gt_px=gt_px,
    )


def compute_probability_stats(proba_fg: np.ndarray, valid_mask: np.ndarray = None) -> dict:
    """
    Compute probability map statistics required for every testing image:
      min, max, mean, median, std, and percentage of valid pixels above 0.1..0.9.
    """
    vals = proba_fg[valid_mask] if valid_mask is not None else proba_fg.ravel()
    stats = {
        "prob_min": round(float(np.min(vals)), 6),
        "prob_max": round(float(np.max(vals)), 6),
        "prob_mean": round(float(np.mean(vals)), 6),
        "prob_median": round(float(np.median(vals)), 6),
        "prob_std": round(float(np.std(vals)), 6),
    }
    for t_int in range(1, 10):
        thr = t_int / 10.0
        stats[f"pct_gt_{t_int/10:.1f}"] = round(100.0 * float(np.mean(vals > thr)), 4)
    return stats
