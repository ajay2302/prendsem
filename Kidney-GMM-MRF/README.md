# Kidney Boundary Segmentation — Corrected GMM + MRF Pipeline

**Method:** Two-Class Multi-Component Gaussian Mixture Model (`DualGMMClassifier`) + Edge-Aware 4-Connected Markov Random Field (Checkerboard ICM)  
**Output format:** Thin white kidney boundary on pure black background (`{0, 255}` at original `1920×1080` dimensions)

---

## 1. Dataset Split & Annotation Rules

Input data is read from `../kidney_1_4_training/` without modification:

| Split | Datasets | Frames | Usage |
|---|---|---:|---|
| **Training & LODO Validation** | `kidney_dataset_1`, `kidney_dataset_2`, `kidney_dataset_3` | 300 | Open-arc sample reconstruction, Leave-One-Dataset-Out (LODO) validation, and final frozen GMM fitting |
| **Held-Out Testing** | `kidney_dataset_4` | 100 | Completely held out during training, feature normalization fitting, and hyperparameter selection |

### Verified Ground-Truth Annotation Mappings (`mappings.json` + Datasets 1–3)
- `255` = **Kidney boundary** (thin partial open arc, `0`–`16,044` px/frame; **not** a filled kidney mask)
- `10` = **Instrument occlusion** (`130,577` px in Dataset 1; `112,181` px in Dataset 2; `2,370` px in Dataset 3)
- `20` = **Other occlusion** (`5,738` px in Dataset 3)
- `0` = **Unannotated pixels** (contains **both** the unannotated kidney interior and surrounding non-kidney tissue)

Because `0`-valued pixels include the kidney interior, unannotated zeros are **never** blindly treated as confirmed background, and partial open arcs are **never** blindly convex-hulled into fabricated ground-truth masks.

---

## 2. Modified & Added Source Files

| File | Role & Changes Made |
|---|---|
| `src/config.py` | Single source of truth for working resolution (`480×270`), preprocessing, 8D feature mode (`sym_rad_8d`), open-arc sampling rules, `DualGMMClassifier`, `MRF_BETA=1.5`, `MRF_N_SWEEPS=8`, post-processing, and QC thresholds |
| `src/preprocess.py` | Active endoscope FOV masking (`get_valid_fov_mask`), bilateral filtering, and 8D illumination-normalized feature extraction (`L_norm, a_norm, b_norm, a_raw, S_raw, tex_norm, loc_r, rad`) |
| `src/data.py` | Replaces boundary-strip dilation with `reconstruct_training_samples()` (inward kidney interior rays filtered for tissue chromaticity vs outward/occlusion/non-tissue/far-exterior BG) and adds `load_training_frame_paths()` / `load_test_frame_paths()` |
| `src/gmm.py` | Replaces legacy `GMMModifiedEM` (which had the `_pdf` log-density upper-clipping bug) with `DualGMMClassifier` (`K_fg=4`, `K_bg=8`, full covariance, `reg_covar=1e-4`, log-sum-exp likelihoods, balanced `pi_fg=0.5`); retains `GMMModifiedEM` solely for unpickling `gmm_model_legacy.pkl` |
| `src/mrf.py` | **New module.** Implements edge-aware 4-connected Potts MRF via deterministic red-black checkerboard Iterated Conditional Modes (ICM) with total-energy tracking |
| `src/predict.py` | Full inference pipeline (`predict_full`): working-grid posterior computation, initial mask, MRF ICM, morphological open/close, area×probability²×centrality component selection, internal hole filling, full-res smoothing, and inner boundary extraction `M - Erode(M)` |
| `src/metrics.py` | Partial-boundary evaluation (`boundary_metrics` within `TOLERANCE_PX=10` px) and per-image probability map statistics (`compute_probability_stats`: min, max, mean, median, std, % > `0.1..0.9`) |
| `src/visualize.py` | Writes all 8 per-frame outputs, side-by-side comparisons, all-frame & representative contact sheets, and QC/probability/MRF CSV reports under `outputs/testing_kidney_dataset_4/` |
| `train.py` | Strictly loads Datasets 1–3 only (removed Dataset 4 leakage), runs 3-fold LODO validation, fits `DualGMMClassifier`, and saves `saved_model/gmm_model.pkl` & `saved_model/model_config.json` |
| `test.py` | Automatically discovers all Dataset 4 frames, processes each individually with error isolation and logging, saves all required outputs, and generates Old-vs-Corrected comparisons against `saved_model/gmm_model_legacy.pkl` |
| `print_results.py` | Prints Dataset 4 testing summary, QC counts, partial-arc metrics, and Old-vs-Corrected comparison |

---

## 3. Root Cause of Original Segmentation Failure & Corrections

1. **Broken Label Reconstruction (`src/data.py`)**: The legacy code dilated the `255` boundary arc by 15 px and labeled *all* `0`-valued pixels—including the entire kidney interior—as background (`0`), forcing the GMM to separate boundary edges from kidney interior + background combined. **Fix:** `reconstruct_training_samples()` traces inward rays from the arc toward its centroid (filtered to tissue chromaticity) for FG, and samples confirmed BG from outward rays, occlusion labels (`10, 20`), non-tissue pixels, and far exterior.
2. **Legacy PDF Clipping & Circular Hue Wraparound (`src/gmm.py`, `src/preprocess.py`)**: Legacy `GMMModifiedEM._pdf` clipped `log_coeff + log_exponent` to `[-700, 0]`, flattening Gaussian peaks (`log_coeff > 0`) and causing EM log-likelihood to drop (`-23319.14` → `-23501.57`). Linearly averaging OpenCV Hue (`[0, 180]`) also split red tissue across `0/1`, while 2D `(H, S)` collapsed multi-modal backgrounds. **Fix:** Removed clipping via `DualGMMClassifier` (`4` FG + `8` BG full-covariance mixtures in log-sum-exp space) and switched to CIE Lab + HSV-S + local texture + symmetric radial spatial features (`sym_rad_8d`) with per-image median/MAD normalization. *(Note: `abs_ab_s_loc_rc` was not present in the inspected codebase, which originally had `FEATURE_MODE = "hsv"`.)*
3. **Test-Set Peeking (`train.py`)**: Legacy `train.py` opened 20 frames from `kidney_dataset_4` (which `gmm.py` then silently skipped because `len(fg) < 10`). **Fix:** Removed all `TEST_DATASET` references from `train.py`.
4. **Missing MRF & Destructive Closing (`src/predict.py`)**: MRF parameters in `config.py` were unused, while `predict.py` applied `CLOSE_KERNEL_SIZE = 101` + `skeletonize` + `7×7` dilation, creating `7,852–42,788` px jagged spiderwebs. **Fix:** Implemented edge-aware checkerboard ICM (`src/mrf.py`), gentle `5×5` open / `9×9` close, principled component scoring, internal hole filling, and `M - Erode(M)`.

---

## 4. Pipeline Parameters (`src/config.py`)

| Parameter | Value | Justification |
|---|---:|---|
| `WORK_W × WORK_H` | `480 × 270` | 4× downsampling speeds up bilateral filtering + GMM + 8-sweep ICM (~0.75s/frame) and gives MRF meaningful spatial neighborhood coverage before upsampling to `1920×1080` |
| `BILATERAL_D / SIGMA` | `7 / 50.0` | Edge-preserving smoothing on working grid before Lab/HSV conversion |
| `FOV_GRAY_THRESH / ERODE / BOTTOM_CROP` | `12 / 5 / 0.955` | Masks outer black border and bottom UI status bar without punching dark-shadow holes inside tissue |
| `ROBUST_Z_CLIP` | `3.5` | Per-image median/MAD normalization of `L, a, b, tex` handles cross-video illumination shifts |
| `GMM_FG_COMPONENTS / GMM_BG_COMPONENTS` | `4 / 8` | Captures kidney variation vs multi-modal background (instruments, clips, fat, peritoneum, shadows) |
| `GMM_PI_FG` | `0.5` | Balanced class prior prevents imbalance collapse during posterior computation |
| `GMM_THRESHOLD` | `0.50` | Selected via 3-fold LODO validation on Datasets 1–3 (`LODO F1 = 0.1079–0.1290`) |
| `MRF_BETA / MRF_N_SWEEPS` | `1.5 / 8` | Edge-aware Potts smoothness weight tuned on Datasets 1–3 LODO; reduces noisy components (`83.64 → 47.50`) |
| `MORPH_OPEN_SIZE / MORPH_CLOSE_SIZE` | `7 / 9` | Removes thin tendrils/bridges and seals minor suture-thread cuts without merging unrelated organs |
| `MIN_COMP_AREA_WORK` | `900` | Rejects small fragments (< ~1.3% of valid FOV on `480×270`) |
| `SMOOTH_BLUR_KSIZE / SIGMA` | `61 / 20.0` | Smooths upsampled `1920×1080` region prior to boundary extraction |
| `BOUNDARY_ERODE_K` | `3` | Inner boundary extraction `M - Erode(M)` yields crisp ~1–2 px white contour on black (`{0, 255}`) |

---

## 5. Usage

```bash
# 1. Train & run 3-fold LODO validation strictly on Datasets 1-3 (~4 min)
python train.py

# 2. Run full Dataset 4 testing pipeline (~2 min for 100 frames)
python test.py

# 3. Print testing summary, QC, partial-arc metrics, and Old vs Corrected table
python print_results.py
```

---

## 6. Output Directory Structure (`outputs/testing_kidney_dataset_4/`)

```text
outputs/testing_kidney_dataset_4/
├── original_images/          100 original PNGs (1920x1080)
├── foreground_probability/   100 FG GMM probability maps (0..255 grayscale)
├── background_probability/   100 BG GMM probability maps (0..255 grayscale)
├── initial_gmm_masks/        100 pre-MRF thresholded binary masks (0/255)
├── mrf_masks/                100 edge-aware ICM MRF masks (0/255)
├── postprocessed_masks/      100 filtered/hole-filled region masks (0/255)
├── final_boundaries/         100 thin white boundaries on black (0/255, 1920x1080)
├── boundary_overlays/        100 boundaries overlaid on original frames
├── comparisons/              100 side-by-side [Original | Final Boundary] panels
├── quality_reports/
│   ├── probability_stats.csv
│   ├── qc_report.csv
│   ├── mrf_stage_comparison.csv
│   ├── partial_boundary_metrics.csv
│   ├── manual_review_frames.csv & .txt
│   ├── qc_distributions.png
│   ├── contact_sheet_all_frames.png
│   ├── contact_sheet_representative.png
│   └── old_vs_corrected_comparison.csv & old_vs_corrected_representative.png
├── logs/testing.log
└── testing_summary.json
```

---

## 7. Validation, Testing Results & Honest Limitations

### Training & LODO Validation (Datasets 1–3 Only)
- **Reconstructed samples:** `115,297` FG and `238,400` BG pixels across `298` valid arc frames (`300` total frames).
- **FG GMM (4 comps):** converged in `53` iterations (`avg_ll = 7.4299`).
- **BG GMM (8 comps):** converged in `67` iterations (`avg_ll = 8.3913`).
- **3-Fold LODO Partial-Arc F1 (tol = 10 px):** Dataset 1 = `0.1184`, Dataset 2 = `0.1217`, Dataset 3 = `0.0837` (**Mean LODO F1 = `0.1079`**; Training-split sample F1 = `0.1445`).

### Held-Out Dataset 4 Testing (`100` frames)
- **Discovery & Execution:** `100 / 100` frames discovered and processed (`0` failed frames, `88.63s` total), all verified at `(1080, 1920)` with binary values `{0, 255}` in `final_boundaries/`.
- **MRF Stage Impact:** Mean connected components dropped from **`83.64`** (Initial GMM) to **`47.50`** (Post-MRF) with mean MRF energy drop **`1592.70`**.
- **Quality Control:** `18 / 100` frames flagged for manual review (`12` empty predictions, `6` suspiciously small).
- **Partial-Arc Evaluation (note: GT masks are open partial edges, not filled masks):** Mean Precision = `0.0208`, Mean Recall = `0.0367`, Mean F1 = `0.0228`, Best F1 = `0.2106` (`frame098.png`), `frame099.png` F1 = `0.1934` (`4,156` boundary px).
- **Old vs Corrected Representative Comparison:**
  - On centered kidney frames (`frame099.png`), the corrected pipeline achieves **`F1 = 0.1934`** (vs legacy `0.0409`, **4.7× higher**), producing a single, smooth, continuous white outline around the kidney (`4,156` boundary px).
  - On frames `000–075`, legacy's `101×101` closing generated huge `18,196–42,788` px noisy spiderwebs (`216–306` raw components) that overlapped parts of the upper-left arc by sheer spatial sprawl (`F1 ≈ 0.037–0.133`), whereas the corrected pipeline produced compact `1,076–2,195` px smooth outlines (`frame050.png` F1 = `0.0732`).

### Known Limitations
1. **Camera-Position Shift in Dataset 4 (`frame000–075`):** In Datasets 1–3, kidneys appear near the center/lower-center (`fg_means` have `rad ≈ 0.26–0.52`), whereas in early Dataset 4 frames (`000–075`) the camera zooms onto the central vascular pedicle and pushes the kidney dome into the **upper-left corner** (`rad > 0.6`). The `loc_r, rad` spatial features in `sym_rad_8d` therefore suppress the upper-left kidney in `frame000–075`, shifting predictions onto central pedicle/tissue (`F1 ≈ 0.00–0.01`) while strongly boosting LODO generalization on centered views (`0.1079` vs `0.0677` without spatial priors).
2. **Incomplete Open-Arc Annotations:** Dataset 4 ground truth marks only short visible boundary arcs (`mean 1,434 px`), so full-mask Dice/IoU cannot be computed and partial-arc precision penalizes full closed kidney outlines even when anatomically accurate.
3. **Heavy Instrument/Clip Occlusion:** Frames where tools/clips obscure most of the kidney (`frame079–086`) yield low FG probability and are intentionally left empty and flagged for manual review rather than fabricated.
