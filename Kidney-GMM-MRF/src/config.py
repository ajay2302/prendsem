"""
config.py  —  Single source of truth for every numerical parameter.
All values are referenced consistently across training, validation, and testing.
"""
import os

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT       = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT  = os.path.join(ROOT, "..", "kidney_1_4_training")

TRAIN_DATASETS = ["kidney_dataset_1", "kidney_dataset_2", "kidney_dataset_3"]
TEST_DATASET   = "kidney_dataset_4"

OUT_TEST   = os.path.join(ROOT, "outputs", "testing_kidney_dataset_4")
OUT_PRED   = os.path.join(OUT_TEST, "final_boundaries")
OUT_COMP   = os.path.join(OUT_TEST, "comparisons")
OUT_REPORT = os.path.join(OUT_TEST, "quality_reports")
MODEL_DIR  = os.path.join(ROOT, "saved_model")

# ── Image & Working Resolution ───────────────────────────────────────────────
IMG_H = 1080
IMG_W = 1920
WORK_W = 480          # 4x downsampled working grid for GMM + MRF speed & spatial scale
WORK_H = 270
KIDNEY_VAL = 255      # pixel value marking kidney boundary arc in GT masks
OCCLUSION_VALS = (10, 20)  # 10 = instrument occlusion, 20 = other occlusion

# ── Preprocessing & FOV Masking ──────────────────────────────────────────────
BILATERAL_D           = 7
BILATERAL_SIGMA_COLOR = 50.0
BILATERAL_SIGMA_SPACE = 50.0

FOV_GRAY_THRESH   = 12     # active endoscope frame threshold (>12)
FOV_ERODE_KERNEL  = 5      # erode FOV border on working grid to avoid edge transition
FOV_BOTTOM_CROP   = 0.955  # exclude bottom UI status bar ("NOT PAIRED WITH TABLE")
TEX_BLUR_KERNEL   = 11     # local texture window size on working grid
TEX_BLUR_SIGMA    = 3.0    # Gaussian sigma for local texture estimate
ROBUST_Z_CLIP     = 3.5    # MAD z-score clip before scaling to [-1, 1]

# ── Feature Representation ───────────────────────────────────────────────────
# 8D symmetric radial + robust Lab/HSV appearance vector:
#   [L_norm, a_norm, b_norm, a_raw, S_raw, tex_norm, loc_r, rad]
# Selected via Leave-One-Dataset-Out CV across Datasets 1-3 (mean F1=0.129 vs 0.093
# with asymmetric loc_c, and 0.067 without spatial priors).
FEATURE_MODE  = "sym_rad_8d"
FEATURE_NAMES = ["L_norm", "a_norm", "b_norm", "a_raw", "S_raw", "tex_norm", "loc_r", "rad"]

# ── Sample Reconstruction from Open Boundary Arcs (Datasets 1-3 only) ────────
# GT masks provide thin open boundary arcs (255), NOT filled kidney masks.
# We reconstruct interior FG samples along inward rays toward the arc centroid
# while filtering out non-tissue tools/clips/glints, and sample BG from outward
# rays, explicit occlusion labels (10, 20), clear non-tissue, and far exterior.
SAMPLE_FG_FRACS       = (0.10, 0.25, 0.45, 0.65, 0.85)
SAMPLE_BG_STEPS       = (8, 18, 32, 50)
MIN_ARC_PIXELS_WORK   = 20
MIN_ARC_MED_RADIUS    = 25.0
MIN_DIST_FROM_ARC_FG  = 2.5
MIN_DIST_FROM_ARC_BG  = 4.0
FAR_EXTERIOR_MULT     = 1.15
FG_TISSUE_A_MIN       = 0.10
FG_TISSUE_S_MIN       = 0.18
FG_TISSUE_CHROMA_MIN  = 0.11
FG_TISSUE_L_MIN       = 0.12
FG_TISSUE_L_MAX       = 0.85
MAX_FG_PER_IMAGE      = 400
MAX_BG_PER_IMAGE      = 800

# ── Two-Class Multi-Component GMM ────────────────────────────────────────────
GMM_FG_COMPONENTS = 4
GMM_BG_COMPONENTS = 8
GMM_COV_TYPE      = "full"
GMM_REG_COVAR     = 1e-4
GMM_MAX_ITER      = 200
GMM_TOL           = 1e-4
GMM_PI_FG         = 0.5    # balanced class prior to prevent imbalance collapse
RANDOM_STATE      = 42

# ── MRF (Edge-Aware Checkerboard ICM on 4-connected 2D Grid) ─────────────────
MRF_BETA     = 1.5         # edge-aware Potts smoothness weight (tuned on Datasets 1-3 LODO)
MRF_N_SWEEPS = 8           # full checkerboard ICM sweeps over all valid pixels

# ── Inference, Post-Processing & Boundary Extraction ─────────────────────────
GMM_THRESHOLD      = 0.50  # posterior P(kidney | x) cutoff (tuned on Datasets 1-3 LODO)
MORPH_OPEN_SIZE    = 7     # working-grid opening kernel to remove thin tendrils/bridges
MORPH_CLOSE_SIZE   = 9     # working-grid closing kernel to seal minor suture-thread cuts
MIN_COMP_AREA_WORK = 900   # minimum component area on 480x270 (~1.3% of valid FOV)
MAX_COMPONENTS     = 2     # primary component + optional adjacent large confident lobe
ADJ_COMP_MIN_SCORE = 0.35
ADJ_COMP_MIN_AREA  = 1500
ADJ_COMP_MIN_PROB  = 0.58
ADJ_COMP_MAX_DIST  = 18    # max pixel gap on 480x270 to include an adjacent clipped lobe
SMOOTH_BLUR_KSIZE  = 61    # full-res binary mask smoothing kernel before boundary extraction
SMOOTH_BLUR_SIGMA  = 20.0
BOUNDARY_ERODE_K   = 3     # inner boundary thickness: M - Erode(M) (crisp 1-2px thin line)

# ── Quality Control Thresholds ───────────────────────────────────────────────
QC_SMALL_AREA_PCT  = 1.5   # flag prediction < 1.5% of valid FOV area
QC_LARGE_AREA_PCT  = 45.0  # flag prediction > 45.0% of valid FOV area
QC_LOW_PROB_MEAN   = 0.04  # flag frame with very low foreground probability mean
QC_LOW_PROB_MAX    = 0.65  # flag frame with low peak foreground probability

# ── Partial-Boundary Evaluation ──────────────────────────────────────────────
TOLERANCE_PX = 10          # spatial tolerance for boundary precision/recall/F1
