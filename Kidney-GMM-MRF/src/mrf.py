"""
mrf.py  —  Edge-Aware 4-Connected Markov Random Field via Checkerboard ICM.

Energy function for binary labeling y ∈ {0=BG, 1=FG}:
  E(y) = Σ_i U_i(y_i) + Σ_{(i,j)∈N4} β · w_ij · I[y_i ≠ y_j]

Unary potentials:
  U_i(1) = -log P(FG | x_i) + log(thr / (1 - thr))
  U_i(0) = -log P(BG | x_i)

Pairwise edge-aware Potts weights:
  w_ij = exp(-||Lab(i) - Lab(j)||^2 / (2 · σ_c^2))
  where σ_c^2 = mean(||Lab(i) - Lab(j)||^2) across valid adjacent pairs.

Optimization:
  Deterministic red-black checkerboard Iterated Conditional Modes (ICM) sweeps
  over all valid FOV pixels (100% pixel coverage per sweep).
"""

import cv2
import numpy as np
from src.config import MRF_BETA, MRF_N_SWEEPS, GMM_THRESHOLD


def _total_energy(
    labels: np.ndarray,
    u_fg: np.ndarray,
    u_bg: np.ndarray,
    w_up: np.ndarray,
    w_left: np.ndarray,
    valid: np.ndarray,
    beta: float,
) -> float:
    unary = float(np.where(labels[valid] == 1, u_fg[valid], u_bg[valid]).sum())
    v_disagree = float((w_up[1:, :] * (labels[1:, :] != labels[:-1, :])).sum())
    h_disagree = float((w_left[:, 1:] * (labels[:, 1:] != labels[:, :-1])).sum())
    return unary + beta * (v_disagree + h_disagree)


def apply_mrf_icm(
    proba_fg: np.ndarray,
    pre_img: np.ndarray,
    valid: np.ndarray,
    beta: float = MRF_BETA,
    n_sweeps: int = MRF_N_SWEEPS,
    thr: float = GMM_THRESHOLD,
) -> tuple:
    """
    Refine binary foreground/background segmentation using edge-aware checkerboard ICM.

    Returns:
      labels         : (H, W) uint8 {0, 1} MRF-refined mask
      energy_history : list of float total MRF energy after init and each sweep
    """
    H, W = proba_fg.shape
    p = np.clip(proba_fg.astype(np.float32), 1e-6, 1.0 - 1e-6)
    bias = float(np.log(max(thr, 1e-6) / max(1.0 - thr, 1e-6)))
    u_fg = -np.log(p) + bias
    u_bg = -np.log(1.0 - p)

    lab = cv2.cvtColor(pre_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    d_up = np.zeros((H, W), np.float32)
    d_up[1:, :] = np.sum((lab[1:, :] - lab[:-1, :]) ** 2, axis=2)
    d_down = np.zeros((H, W), np.float32)
    d_down[:-1, :] = d_up[1:, :]

    d_left = np.zeros((H, W), np.float32)
    d_left[:, 1:] = np.sum((lab[:, 1:] - lab[:, :-1]) ** 2, axis=2)
    d_right = np.zeros((H, W), np.float32)
    d_right[:, :-1] = d_left[:, 1:]

    valid_v = valid[1:, :] & valid[:-1, :]
    valid_h = valid[:, 1:] & valid[:, :-1]
    all_d = np.concatenate([d_up[1:, :][valid_v], d_left[:, 1:][valid_h]])
    two_sig2 = max(2.0 * float(np.mean(all_d)), 1e-3) if len(all_d) > 0 else 1.0

    w_up = np.exp(-d_up / two_sig2)
    w_up[0, :] = 0.0
    w_down = np.exp(-d_down / two_sig2)
    w_down[-1, :] = 0.0
    w_left = np.exp(-d_left / two_sig2)
    w_left[:, 0] = 0.0
    w_right = np.exp(-d_right / two_sig2)
    w_right[:, -1] = 0.0
    w_sum = w_up + w_down + w_left + w_right

    labels = ((proba_fg >= thr) & valid).astype(np.uint8)
    grid = np.indices((H, W)).sum(axis=0)
    cb0 = (grid % 2 == 0) & valid
    cb1 = (grid % 2 == 1) & valid

    energy_history = [_total_energy(labels, u_fg, u_bg, w_up, w_left, valid, beta)]

    for _ in range(n_sweeps):
        for cb in (cb0, cb1):
            l_up = np.zeros_like(labels)
            l_up[1:, :] = labels[:-1, :]
            l_down = np.zeros_like(labels)
            l_down[:-1, :] = labels[1:, :]
            l_left = np.zeros_like(labels)
            l_left[:, 1:] = labels[:, :-1]
            l_right = np.zeros_like(labels)
            l_right[:, :-1] = labels[:, 1:]

            agree_fg = w_up * l_up + w_down * l_down + w_left * l_left + w_right * l_right
            e_fg = u_fg + beta * (w_sum - agree_fg)
            e_bg = u_bg + beta * agree_fg
            labels[cb] = (e_fg[cb] < e_bg[cb]).astype(np.uint8)

        energy_history.append(_total_energy(labels, u_fg, u_bg, w_up, w_left, valid, beta))

    labels[~valid] = 0
    return labels, energy_history
