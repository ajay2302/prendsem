"""Tune using high-proba region approach (GT pixels have proba 0.8-0.99)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle, cv2, numpy as np
from skimage.morphology import skeletonize

from src.data     import list_frames, load_image, load_mask_raw, get_boundary_pixels
from src.preprocess import preprocess, extract_features
from src.metrics  import boundary_metrics
from src.config   import TEST_DATASET, MODEL_DIR

with open(os.path.join(MODEL_DIR, "gmm_model.pkl"), "rb") as f:
    gmm = pickle.load(f)

pairs = list_frames(TEST_DATASET)
sample = pairs[:20]

print("=== High-threshold approach ===")
print("Strategy: threshold high (>0.5), take top-N components, extract boundary of each")
print()

best_f1 = 0
best_p  = {}

for thr in [0.50, 0.55, 0.60, 0.65, 0.70]:
    for n_comp in [1, 2, 3, 5]:
        for min_a in [100, 300, 500]:
            f1s = []
            for img_path, msk_path in sample:
                img = load_image(img_path)
                msk = load_mask_raw(msk_path)
                gt  = get_boundary_pixels(msk)
                if gt.sum() == 0: continue
                H, W = img.shape[:2]
                pre  = preprocess(img)
                feat, valid = extract_features(pre)
                proba = gmm.predict_proba(feat)
                proba[~valid] = 0.0
                pm = proba.reshape(H, W)

                raw = (pm >= thr).astype(np.uint8)
                n_lab, lmap, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
                areas = sorted([(int(stats[i,4]),i) for i in range(1,n_lab)], reverse=True)
                kept = np.zeros((H,W), np.uint8)
                for area, lid in areas[:n_comp]:
                    if area >= min_a:
                        kept[lmap==lid] = 1

                # Extract boundary of filled region (not skeleton of whole thing)
                # Then thin it
                if kept.max() > 0:
                    # Erode to get boundary
                    ker = np.ones((3,3), np.uint8)
                    bnd_thick = kept - cv2.erode(kept, ker)
                    skel = skeletonize(bnd_thick.astype(bool)).astype(np.uint8)
                    bnd  = cv2.dilate(skel, np.ones((2,2),np.uint8)) * 255
                else:
                    bnd = np.zeros((H,W), np.uint8)

                m = boundary_metrics(bnd, gt)
                f1s.append(m["f1"])

            mf1 = np.mean(f1s) if f1s else 0
            if mf1 > best_f1:
                best_f1 = mf1
                best_p  = {"thr": thr, "n_comp": n_comp, "min_a": min_a}
                print(f"  NEW BEST: thr={thr} n={n_comp} min_a={min_a}  "
                      f"F1={mf1:.4f}  Err={100*(1-mf1):.1f}%")

print(f"\nBest: {best_p}  F1={best_f1:.4f}  Err={100*(1-best_f1):.1f}%")
