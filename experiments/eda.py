"""Exploratory data analysis of FER2013.

Outputs (experiments/figures, experiments/results/eda.json):
  class distribution, sample grid, per-class mean faces, intensity statistics,
  exact duplicates (within train and train/test overlap), low-contrast outliers,
  PCA explained variance and a t-SNE projection of HOG features.

Run:  .venv/bin/python experiments/eda.py
"""
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from common import CLASSES, FIGS, SEED, image_hash, load_fer, save_json

plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})
d = load_fer()
x_tv = np.concatenate([d['x_train'], d['x_val']])
y_tv = np.concatenate([d['y_train'], d['y_val']])
x_te, y_te = d['x_test'], d['y_test']
out = {}

# ── 1. Class distribution ──
cnt_tv = np.bincount(y_tv, minlength=7)
cnt_te = np.bincount(y_te, minlength=7)
out['n_train_full'] = int(len(y_tv))
out['n_train'] = int(len(d['y_train']))
out['n_val'] = int(len(d['y_val']))
out['n_test'] = int(len(y_te))
out['class_counts_train_full'] = dict(zip(CLASSES, cnt_tv.tolist()))
out['class_counts_test'] = dict(zip(CLASSES, cnt_te.tolist()))
out['imbalance_ratio_max_min'] = float(cnt_tv.max() / cnt_tv.min())
out['majority_test_accuracy'] = float(cnt_te.max() / cnt_te.sum())

fig, ax = plt.subplots(figsize=(6, 2.8))
w = 0.4
ax.bar(np.arange(7) - w / 2, cnt_tv / cnt_tv.sum() * 100, w, label=f'train (n={cnt_tv.sum():,})')
ax.bar(np.arange(7) + w / 2, cnt_te / cnt_te.sum() * 100, w, label=f'test (n={cnt_te.sum():,})')
ax.set_xticks(range(7), CLASSES)
ax.set_ylabel('% of split')
ax.set_title('FER2013 class distribution')
ax.legend()
fig.tight_layout()
fig.savefig(f'{FIGS}/eda_class_distribution.png')
plt.close(fig)

# ── 2. Sample grid and mean faces ──
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(7, 9, figsize=(6.3, 5.2))
for ci, c in enumerate(CLASSES):
    idx = rng.choice(np.where(y_tv == ci)[0], 8, replace=False)
    mean_face = x_tv[y_tv == ci].mean(0)
    axes[ci, 0].imshow(mean_face, cmap='gray')
    axes[ci, 0].set_ylabel(c, rotation=0, ha='right', va='center')
    for j, k in enumerate(idx):
        axes[ci, j + 1].imshow(x_tv[k], cmap='gray')
    for a in axes[ci]:
        a.set_xticks([]); a.set_yticks([])
axes[0, 0].set_title('mean', fontsize=8)
fig.suptitle('Per-class mean face (col 1) and 8 random training samples')
fig.tight_layout()
fig.savefig(f'{FIGS}/eda_samples.png')
plt.close(fig)

# ── 3. Intensity statistics ──
means = x_tv.reshape(len(x_tv), -1).mean(1)
stds = x_tv.reshape(len(x_tv), -1).std(1)
out['pixel_mean'] = float(x_tv.mean())
out['pixel_std'] = float(x_tv.std())
out['per_class_image_mean'] = {c: float(means[y_tv == i].mean()) for i, c in enumerate(CLASSES)}
out['per_class_image_std'] = {c: float(stds[y_tv == i].mean()) for i, c in enumerate(CLASSES)}

fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
axes[0].hist(means, bins=60, color='tab:blue')
axes[0].set_xlabel('per-image mean intensity (0-255)'); axes[0].set_ylabel('# images')
axes[0].set_title('Brightness')
axes[1].hist(stds, bins=60, color='tab:orange')
axes[1].set_xlabel('per-image std of intensity'); axes[1].set_ylabel('# images')
axes[1].set_title('Contrast (low tail = near-blank outliers)')
fig.tight_layout()
fig.savefig(f'{FIGS}/eda_intensity.png')
plt.close(fig)

# ── 4. Outliers: near-constant images ──
low = np.where(stds < 5)[0]
out['n_near_blank_train'] = int(len(low))
out['near_blank_by_class'] = dict(zip(CLASSES, np.bincount(y_tv[low], minlength=7).tolist()))
if len(low):
    k = min(len(low), 8)
    fig, axes = plt.subplots(1, k, figsize=(k * 0.9, 1.2))
    axes = np.atleast_1d(axes)
    for a, i in zip(axes, low[:k]):
        a.imshow(x_tv[i], cmap='gray', vmin=0, vmax=255); a.axis('off')
        a.set_title(CLASSES[y_tv[i]], fontsize=6)
    fig.tight_layout(); fig.savefig(f'{FIGS}/eda_outliers.png'); plt.close(fig)

# ── 5. Exact duplicates ──
h_tv = [image_hash(im) for im in x_tv]
h_te = [image_hash(im) for im in x_te]
groups = defaultdict(list)
for i, h in enumerate(h_tv):
    groups[h].append(i)
dup_groups = [g for g in groups.values() if len(g) > 1]
conflicting = [g for g in dup_groups if len(set(y_tv[g])) > 1]
te_set = set(h_te)
overlap = sum(1 for h in set(h_tv) if h in te_set)
te_in_train = sum(1 for h in h_te if h in groups)
lab_tv = {h: set(y_tv[g]) for h, g in groups.items()}
te_overlap_conflict = sum(1 for h, y in zip(h_te, y_te) if h in lab_tv and y not in lab_tv[h])
out['dup_groups_within_train'] = len(dup_groups)
out['dup_images_within_train'] = int(sum(len(g) for g in dup_groups))
out['dup_groups_conflicting_labels'] = len(conflicting)
out['test_images_also_in_train'] = int(te_in_train)
out['test_overlap_with_different_label'] = int(te_overlap_conflict)

# ── 6. PCA structure ──
X = (x_tv.reshape(len(x_tv), -1) / 255.0).astype(np.float32)
pca = PCA(n_components=300, random_state=SEED).fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
out['pca_components_for_90pct'] = int(np.searchsorted(cum, 0.90) + 1)
out['pca_components_for_95pct'] = int(np.searchsorted(cum, 0.95) + 1)
fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
axes[0].plot(np.arange(1, 301), cum)
axes[0].axhline(0.9, ls='--', c='gray'); axes[0].axhline(0.95, ls=':', c='gray')
axes[0].set_xlabel('# principal components'); axes[0].set_ylabel('cumulative explained variance')
axes[0].set_title('PCA on raw pixels')
for i in range(8):
    pass
comp = pca.components_[:8].reshape(8, 48, 48)
axes[1].imshow(np.vstack([np.hstack(comp[:4]), np.hstack(comp[4:])]), cmap='RdBu')
axes[1].set_title('First 8 eigenfaces'); axes[1].axis('off')
fig.tight_layout(); fig.savefig(f'{FIGS}/eda_pca.png'); plt.close(fig)

# ── 7. t-SNE of HOG features on a stratified subsample ──
sub = np.concatenate([rng.choice(np.where(y_tv == c)[0], min(400, (y_tv == c).sum()), replace=False)
                      for c in range(7)])
H = np.stack([hog(x_tv[i], orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2))
              for i in sub])
Hp = PCA(n_components=50, random_state=SEED).fit_transform(H)
emb = TSNE(n_components=2, random_state=SEED, perplexity=30, init='pca').fit_transform(Hp)
fig, ax = plt.subplots(figsize=(5, 4))
for c in range(7):
    m = y_tv[sub] == c
    ax.scatter(emb[m, 0], emb[m, 1], s=3, label=CLASSES[c], alpha=0.6)
ax.legend(markerscale=4, fontsize=7); ax.set_xticks([]); ax.set_yticks([])
ax.set_title('t-SNE of HOG features (400/class, train split)')
fig.tight_layout(); fig.savefig(f'{FIGS}/eda_tsne_hog.png'); plt.close(fig)

save_json(out, 'eda.json')
for k, v in out.items():
    print(k, v)
