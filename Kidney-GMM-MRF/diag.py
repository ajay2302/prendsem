"""Diagnose why the proba is very high everywhere."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle, cv2, numpy as np

from src.data import list_frames, load_image, load_mask_raw, get_boundary_pixels, get_training_mask
from src.preprocess import preprocess, extract_features
from src.config import TEST_DATASET, TRAIN_DATASETS, MODEL_DIR, DATA_ROOT

with open(os.path.join(MODEL_DIR, "gmm_model.pkl"), "rb") as f:
    gmm = pickle.load(f)

print(f"μ_FG = {gmm.mu_fg}")
print(f"μ_BG = {gmm.mu_bg}")
print(f"σ    = {gmm.sigma}")

# Check test image HSV distributions
test_img_path = os.path.join(DATA_ROOT, TEST_DATASET, "left_frames", "frame000.png")
test_msk_path = os.path.join(DATA_ROOT, TEST_DATASET, "ground_truth", "frame000.png")
img = load_image(test_img_path)
msk = load_mask_raw(test_msk_path)
gt  = get_boundary_pixels(msk)
H, W = img.shape[:2]
pre  = preprocess(img)
feat, valid = extract_features(pre)

gt_flat = gt.flatten().astype(bool)
bg_flat = ~gt_flat & valid

fg_feats = feat[gt_flat & valid]
bg_feats = feat[bg_flat]
all_feats = feat[valid]

print(f"\nTest frame000:")
print(f"  GT boundary px: {gt_flat.sum()}")
print(f"  FG HSV(H,S) mean: {fg_feats.mean(axis=0).round(4)}  std: {fg_feats.std(axis=0).round(4)}")
print(f"  BG HSV(H,S) mean: {bg_feats.mean(axis=0).round(4)}  std: {bg_feats.std(axis=0).round(4)}")
print(f"  ALL valid px HSV mean: {all_feats.mean(axis=0).round(4)}")

# The issue: test dataset_4 may have very different HSV distributions than training
# Check a training image for comparison
train_img_path = os.path.join(DATA_ROOT, TRAIN_DATASETS[0], "left_frames", "frame000.png")
train_msk_path = os.path.join(DATA_ROOT, TRAIN_DATASETS[0], "ground_truth", "frame000.png")
timg = load_image(train_img_path)
tmsk = load_mask_raw(train_msk_path)
tgt  = get_training_mask(tmsk)
tpre = preprocess(timg)
tfeat, tvalid = extract_features(tpre)
tfg = tfeat[tgt.flatten().astype(bool) & tvalid]
tbg = tfeat[~tgt.flatten().astype(bool) & tvalid]
print(f"\nTraining dataset_1 frame000:")
print(f"  FG HSV(H,S) mean: {tfg.mean(axis=0).round(4)}  std: {tfg.std(axis=0).round(4)}")
print(f"  BG HSV(H,S) mean: {tbg.mean(axis=0).round(4)}  std: {tbg.std(axis=0).round(4)}")

# Domain shift analysis
print(f"\nDomain shift (train vs test):")
print(f"  FG H-shift: {abs(fg_feats[:,0].mean() - tfg[:,0].mean()):.4f}")
print(f"  FG S-shift: {abs(fg_feats[:,1].mean() - tfg[:,1].mean()):.4f}")
print(f"  BG H-shift: {abs(bg_feats[:,0].mean() - tbg[:,0].mean()):.4f}")
print(f"  BG S-shift: {abs(bg_feats[:,1].mean() - tbg[:,1].mean()):.4f}")
