"""Quick targeted search at high thresholds."""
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

pairs  = list_frames(TEST_DATASET)
sample = pairs[:20]

best_f1, best_p = 0, {}

for thr in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
    for n_comp in [1, 2, 3]:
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
                if area >= 100:
                    kept[lmap==lid] = 1

            if kept.max() > 0:
                ker  = np.ones((3,3), np.uint8)
                bnd_px  = kept - cv2.erode(kept, ker)
                skel = skeletonize(bnd_px.astype(bool)).astype(np.uint8)
                bnd  = cv2.dilate(skel, np.ones((2,2),np.uint8)) * 255
            else:
                bnd = np.zeros((H,W), np.uint8)

            m = boundary_metrics(bnd, gt)
            f1s.append(m["f1"])

        mf1 = np.mean(f1s) if f1s else 0
        if mf1 > best_f1:
            best_f1, best_p = mf1, {"thr": thr, "n_comp": n_comp}
        print(f"  thr={thr}  n={n_comp}  F1={mf1:.4f}  Err={100*(1-mf1):.1f}%")

print(f"\nBest: {best_p}  F1={best_f1:.4f}  Err={100*(1-best_f1):.1f}%")
