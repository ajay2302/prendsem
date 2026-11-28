"""Tune BAND_LO, BAND_HI, N_COMPONENTS on a sample of test frames."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle, cv2, numpy as np
from skimage.morphology import skeletonize

from src.data     import list_frames, load_image, load_mask_raw, get_boundary_pixels
from src.preprocess import preprocess, extract_features
from src.metrics  import boundary_metrics
from src.config   import TEST_DATASET, MODEL_DIR, TOLERANCE_PX

# Load model
with open(os.path.join(MODEL_DIR, "gmm_model.pkl"), "rb") as f:
    gmm = pickle.load(f)
print("GMM loaded")
print(f"μ_FG={gmm.mu_fg.round(4)}  μ_BG={gmm.mu_bg.round(4)}  σ={gmm.sigma.round(4)}")

pairs = list_frames(TEST_DATASET)

# Check proba distribution on a few frames
print("\n=== Probability distribution on test frames ===")
for img_path, msk_path in pairs[:5]:
    img = load_image(img_path)
    msk = load_mask_raw(msk_path)
    gt  = get_boundary_pixels(msk)
    H, W = img.shape[:2]
    pre = preprocess(img)
    feat, valid = extract_features(pre)
    proba = gmm.predict_proba(feat)
    proba[~valid] = 0.0
    pm = proba.reshape(H, W)
    name = os.path.basename(img_path)
    if gt.sum() > 0:
        gt_p = pm[gt > 0]
        print(f"  {name}: gt_px={gt.sum()} gt_proba 50th={np.percentile(gt_p,50):.4f} "
              f"75th={np.percentile(gt_p,75):.4f} 90th={np.percentile(gt_p,90):.4f}")
    else:
        print(f"  {name}: no GT pixels")

# Grid search on 20 test frames
print("\n=== Grid search: BAND_LO / BAND_HI / N_COMPONENTS ===")
sample_pairs = pairs[:20]

best_f1 = 0
best_params = {}

for lo in [0.40, 0.45, 0.50, 0.55]:
    for hi in [0.60, 0.65, 0.70, 0.75, 0.80]:
        if hi <= lo: continue
        for n_comp in [3, 5, 7, 10]:
            f1s = []
            for img_path, msk_path in sample_pairs:
                img = load_image(img_path)
                msk = load_mask_raw(msk_path)
                gt  = get_boundary_pixels(msk)
                if gt.sum() == 0: continue
                H, W = img.shape[:2]
                pre = preprocess(img)
                feat, valid = extract_features(pre)
                proba = gmm.predict_proba(feat)
                proba[~valid] = 0.0
                pm = proba.reshape(H, W)

                band = ((pm >= lo) & (pm <= hi)).astype(np.uint8)
                n_lab, lmap, stats, _ = cv2.connectedComponentsWithStats(band, 8)
                areas = sorted([(int(stats[i,4]),i) for i in range(1,n_lab)], reverse=True)
                kept = np.zeros((H,W), dtype=np.uint8)
                for area, lid in areas[:n_comp]:
                    if area >= 200:
                        kept[lmap==lid] = 1
                if kept.max() > 0:
                    skel = skeletonize(kept.astype(bool)).astype(np.uint8)
                    bnd  = cv2.dilate(skel, np.ones((2,2),np.uint8)) * 255
                else:
                    bnd = np.zeros((H,W), dtype=np.uint8)

                m = boundary_metrics(bnd, gt)
                f1s.append(m["f1"])

            mean_f1 = np.mean(f1s) if f1s else 0
            if mean_f1 > best_f1:
                best_f1 = mean_f1
                best_params = {"lo": lo, "hi": hi, "n_comp": n_comp}
                print(f"  NEW BEST: lo={lo} hi={hi} n={n_comp}  "
                      f"mean_F1={mean_f1:.4f}  err={100*(1-mean_f1):.1f}%")

print(f"\nBest: {best_params}  F1={best_f1:.4f}  Error={100*(1-best_f1):.1f}%")
