"""Which face regions matter? Random-forest impurity importance over raw HOG features.

HOG (9 orientations, 6x6-px cells, 2x2-cell blocks) on 48x48 images gives a 7x7 grid of
overlapping blocks, each covering 12x12 pixels with stride 6. A random forest is fit on the
raw (un-PCA'd) 1,764-d HOG vectors of the TRAIN split, and its importances are summed per
block and spread back onto the pixels each block covers.

Outputs: figures/hog_importance.png, results/importance.json
Run:  .venv/bin/python experiments/importance.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from common import FIGS, SEED, load_fer, save_json

d = load_fer()
H = lambda X: np.stack([hog(im, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2),
                            feature_vector=True) for im in X]).astype(np.float32)
Xtr, Xva = H(d['x_train']), H(d['x_val'])
rf = RandomForestClassifier(n_estimators=300, max_depth=20, max_features=0.2,
                            class_weight='balanced_subsample', n_jobs=-1, random_state=SEED)
rf.fit(Xtr, d['y_train'])
val_f1 = f1_score(d['y_val'], rf.predict(Xva), average='macro')

imp = rf.feature_importances_.reshape(7, 7, 2, 2, 9)
block = imp.sum(axis=(2, 3, 4))                       # 7x7 block importance
orient = imp.sum(axis=(0, 1, 2, 3))                   # 9 orientation bins
pix = np.zeros((48, 48))
cover = np.zeros((48, 48))                            # interior pixels are covered by up to 4 blocks
for i in range(7):
    for j in range(7):
        pix[6 * i:6 * i + 12, 6 * j:6 * j + 12] += block[i, j]
        cover[6 * i:6 * i + 12, 6 * j:6 * j + 12] += 1
pix = pix / cover                                     # average importance of the blocks covering a pixel
mean_face = np.concatenate([d['x_train'], d['x_val']]).mean(0)

# share of importance in the eye band (rows 12-24) and mouth band (rows 30-44)
eye = pix[12:24].sum() / pix.sum()
mouth = pix[30:44].sum() / pix.sum()
fig, axes = plt.subplots(1, 2, figsize=(4.0, 2.2))
axes[0].imshow(mean_face, cmap='gray'); axes[0].set_title('mean training face', fontsize=8)
axes[1].imshow(mean_face, cmap='gray'); axes[1].imshow(pix, cmap='inferno', alpha=0.6)
axes[1].set_title('RF importance per region', fontsize=8)
for a in axes:
    a.axis('off')
fig.tight_layout(); fig.savefig(f'{FIGS}/hog_importance.png', dpi=160); plt.close(fig)

out = dict(val_macro_f1_raw_hog_rf=float(val_f1), eye_band_share=float(eye), mouth_band_share=float(mouth),
           orientation_share=(orient / orient.sum()).tolist(),
           top_blocks=[[int(i), int(j), float(block[i, j])] for i, j in
                       np.dstack(np.unravel_index(np.argsort(-block.ravel())[:5], block.shape))[0]])
save_json(out, 'importance.json')
print(out)
