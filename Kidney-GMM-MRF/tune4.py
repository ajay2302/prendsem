"""Check what high-threshold predictions look like and explore MRF + morphology."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle, cv2, numpy as np
from skimage.morphology import skeletonize, thin

from src.data import list_frames, load_image, load_mask_raw, get_boundary_pixels
from src.preprocess import preprocess, extract_features
from src.metrics import boundary_metrics
from src.config import TEST_DATASET, MODEL_DIR

with open(os.path.join(MODEL_DIR, "gmm_model.pkl"), "rb") as f:
    gmm = pickle.load(f)

pairs  = list_frames(TEST_DATASET)

# Check one good frame in detail
img_path, msk_path = pairs[0]
img = load_image(img_path)
msk = load_mask_raw(msk_path)
gt  = get_boundary_pixels(msk)
H, W = img.shape[:2]
pre  = preprocess(img)
feat, valid = extract_features(pre)
proba = gmm.predict_proba(feat)
proba[~valid] = 0.0
pm = proba.reshape(H, W)

print("frame000 GT pixels:", gt.sum())
print("Proba stats at GT pixels:", np.percentile(pm[gt>0],[10,25,50,75,90]).round(4))
print("Proba stats overall:", np.percentile(pm[valid.reshape(H,W)],[75,90,95,99,99.5].copy()).round(4))

# Full exploration: what threshold gives us approx. the right NUMBER of pixels?
print("\n--- Threshold vs pixel count ---")
for thr in [0.85, 0.87, 0.90, 0.92, 0.95]:
    cnt = int((pm >= thr).sum())
    n_lab, lmap, stats, _ = cv2.connectedComponentsWithStats((pm>=thr).astype(np.uint8), 8)
    areas = sorted([int(stats[i,4]) for i in range(1,n_lab)], reverse=True)
    print(f"  thr={thr}: {cnt:7,} px  comps={n_lab-1}  top3={areas[:3]}")

# Try: use the LARGEST component at thr=0.90, extract its boundary
# compare sizes with GT
thr = 0.90
raw = (pm >= thr).astype(np.uint8)
n_lab, lmap, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
areas = sorted([(int(stats[i,4]),i) for i in range(1,n_lab)], reverse=True)
print(f"\nAt thr={thr}: top-5 component areas: {[a for a,_ in areas[:5]]}")

# Morphological closing to merge nearby high-prob blobs
for close_sz in [0, 11, 21, 31, 41]:
    region = np.zeros((H,W),np.uint8)
    for area, lid in areas[:3]:
        if area >= 100: region[lmap==lid] = 1
    if close_sz > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(close_sz,close_sz))
        region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, k)
    # Extract boundary
    ker = np.ones((3,3),np.uint8)
    bnd_px = region - cv2.erode(region, ker)
    if bnd_px.max() > 0:
        skel = skeletonize(bnd_px.astype(bool)).astype(np.uint8)
        bnd  = cv2.dilate(skel, np.ones((2,2),np.uint8)) * 255
    else:
        bnd = np.zeros((H,W),np.uint8)
    m = boundary_metrics(bnd, gt)
    print(f"  close={close_sz:2d}: region_px={region.sum():7,}  "
          f"bnd_px={(bnd>0).sum():5,}  F1={m['f1']:.4f}  Err={m['error_pct']:.1f}%")
