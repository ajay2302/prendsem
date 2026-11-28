import cv2, numpy as np, os

BASE = r'C:\Users\AJAY\Desktop\SEM-5\PROBLEMISTIC-REASONING\endsem\kidney_1_4_training'

for ds in ['kidney_dataset_1','kidney_dataset_2','kidney_dataset_3','kidney_dataset_4']:
    msk_path = os.path.join(BASE, ds, 'ground_truth', 'frame099.png')
    img_path = os.path.join(BASE, ds, 'left_frames',  'frame099.png')
    msk = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.imread(img_path)
    if msk is None:
        print(f'{ds}: MISSING')
        continue
    kp = (msk == 255)
    print(f'{ds} frame099: img={img.shape} unique={np.unique(msk).tolist()} kidney_px={kp.sum()}')
    if kp.sum() > 0:
        rows = np.argwhere(kp)
        print(f'  bbox: rows {rows[:,0].min()}-{rows[:,0].max()}  cols {rows[:,1].min()}-{rows[:,1].max()}')
        # Component analysis
        n, lmap, stats, _ = cv2.connectedComponentsWithStats(kp.astype(np.uint8), 8)
        for i in range(1, n):
            print(f'  component {i}: area={stats[i,4]} px')

# Also check frame000 of dataset1 (the smooth arc we saw in the GT screenshot)
print()
print('=== frame000 dataset1 (classic arc) ===')
msk = cv2.imread(os.path.join(BASE, 'kidney_dataset_1', 'ground_truth', 'frame000.png'), cv2.IMREAD_GRAYSCALE)
kp = (msk == 255)
n, lmap, stats, _ = cv2.connectedComponentsWithStats(kp.astype(np.uint8), 8)
print(f'kidney_px={kp.sum()} components={n-1}')
for i in range(1, n):
    print(f'  comp {i}: area={stats[i,4]}')
