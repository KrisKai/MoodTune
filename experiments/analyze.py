"""Aggregate experiment outputs into the tables/figures used in project_report.pdf.

Reads experiments/results/*.json|npy and writes:
  results/summary.json                 every number quoted in the report
  figures/model_comparison.png         test macro-F1 / accuracy for all model families
  figures/tuning_sensitivity.png       validation macro-F1 across the search grids
  figures/cnn_curves.png               train/val curves of the CNNs (overfitting)
  figures/confusion_best.png           row-normalised confusion matrix of the best model
  figures/per_class_f1.png             per-class F1 for representative models
  figures/failures.png                 most confident test errors of the best model
  figures/dedup_robustness.png         full vs de-duplicated test set

Run:  .venv/bin/python experiments/analyze.py
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from common import CLASSES, FIGS, RESULTS, image_hash, load_fer, save_json

plt.rcParams.update({'font.size': 8, 'figure.dpi': 160, 'axes.spines.top': False,
                     'axes.spines.right': False})
d = load_fer()
yte = d['y_test']
S = {}

# ── test images that also occur (pixel-identical) in train+val ──
train_hashes = {image_hash(x) for x in np.concatenate([d['x_train'], d['x_val']])}
dup_mask = np.array([image_hash(x) in train_hashes for x in d['x_test']])
clean = ~dup_mask
S['n_test_dup'] = int(dup_mask.sum())
S['n_test_clean'] = int(clean.sum())


def score(pred, mask=None):
    m = slice(None) if mask is None else mask
    return dict(acc=float(accuracy_score(yte[m], pred[m])),
                f1=float(f1_score(yte[m], pred[m], average='macro')))


# ── classical baselines ──
base = json.load(open(f'{RESULTS}/baselines.json'))
rows = []
for r in base:
    short = r['model'].split(' (')[0].replace(' ', '_')
    f = f'{RESULTS}/baseline_pred_{r["features"]}_{short}.npy'
    pred = np.load(f) if os.path.exists(f) else None
    rows.append(dict(
        name=f'{r["model"]} [{r["features"]}]', family=r['model'], features=r['features'],
        params=r['best_params'], grid=r['grid_size'],
        val_f1=r['val']['macro_f1'], test_acc=r['test']['accuracy'], test_f1=r['test']['macro_f1'],
        fit_s=r['final_fit_seconds'], pred_s=r['test_predict_seconds'],
        clean=score(pred, clean) if pred is not None else None,
        dup=score(pred, dup_mask) if pred is not None else None,
        per_class_f1={c: r['test']['per_class'][c]['f1-score'] for c in CLASSES}))

# ── CNNs ──
cnn = {}
for f in sorted(glob.glob(f'{RESULTS}/cnn_*.json')):
    r = json.load(open(f))
    probs = np.load(f'{RESULTS}/cnn_{r["tag"]}_test_probs.npy')
    pred = probs.argmax(1)
    cnn[r['tag']] = dict(
        r=r, probs=probs, pred=pred,
        val_f1=r['val']['macro_f1'], test_acc=r['test']['accuracy'], test_f1=r['test']['macro_f1'],
        tta_acc=r['test_tta']['accuracy'], tta_f1=r['test_tta']['macro_f1'],
        clean=score(pred, clean), dup=score(pred, dup_mask),
        # wall-clock can include laptop sleep; median epoch time x epochs is robust to that
        epoch=r['selected_epoch'],
        secs=float(np.median([h['seconds'] for h in r['history']]) * len(r['history'])),
        params=r['params'],
        per_class_f1={c: r['test_tta']['per_class'][c]['f1-score'] for c in CLASSES})

# group seeds: small_full_s0/s1/s2 -> small_full
groups = defaultdict(list)
for tag, v in cnn.items():
    groups[tag.rsplit('_s', 1)[0]].append(v)
cnn_summary = {}
for g, vs in groups.items():
    def ms(key, sub=None):
        a = np.array([(v[key][sub] if sub else v[key]) for v in vs])
        return [float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0]
    cnn_summary[g] = dict(n_seeds=len(vs), val_f1=ms('val_f1'), test_acc=ms('test_acc'),
                          test_f1=ms('test_f1'), tta_acc=ms('tta_acc'), tta_f1=ms('tta_f1'),
                          clean_acc=ms('clean', 'acc'), clean_f1=ms('clean', 'f1'),
                          dup_acc=ms('dup', 'acc'),
                          epoch=ms('epoch'), minutes=ms('secs'), params=vs[0]['params'],
                          per_class_f1={c: float(np.mean([v['per_class_f1'][c] for v in vs]))
                                        for c in CLASSES})
for g in cnn_summary:
    cnn_summary[g]['minutes'] = [x / 60 for x in cnn_summary[g]['minutes']]

S['baselines'] = rows
S['cnn'] = cnn_summary

# ── best model by VALIDATION macro-F1 among protocol-compliant models ──
best_tag = max(cnn, key=lambda t: cnn[t]['val_f1'])
S['best_model_by_val'] = best_tag
best = cnn[best_tag]

# ── Fig: model comparison ──
labels, f1s, accs, colors = [], [], [], []
fam_order = ['Majority class', 'Logistic regression', 'Linear SVM', 'k-NN', 'Random forest',
             'Gradient boosting (HGB)', 'RBF SVM']
for fam in fam_order:
    for r in rows:
        if r['family'] == fam and r['features'] == 'HOG-PCA':
            short = {'Majority class': 'Majority', 'Logistic regression': 'LogReg', 'Linear SVM': 'Lin. SVM',
                     'Random forest': 'Rand. forest', 'Gradient boosting (HGB)': 'Grad. boost',
                     'RBF SVM': 'RBF SVM', 'k-NN': 'k-NN'}[fam]
            labels.append(short + '\n(HOG)'); f1s.append(r['test_f1'])
            accs.append(r['test_acc']); colors.append('#9e9e9e')
NICE = {'small_plain': 'Scratch CNN\nno aug', 'small_full': 'Scratch CNN\nfull recipe',
        'resnet18_96_full': 'ResNet-18\npretrained', 'effb0_96_full': 'EffNet-B0\npretrained'}
for g in ['small_plain', 'small_full', 'resnet18_96_full', 'effb0_96_full']:
    if g in cnn_summary:
        labels.append(NICE[g]); f1s.append(cnn_summary[g]['tta_f1'][0])
        accs.append(cnn_summary[g]['tta_acc'][0]); colors.append('#1f77b4')
fig, ax = plt.subplots(figsize=(7.2, 2.8))
x = np.arange(len(labels))
ax.bar(x - 0.2, accs, 0.4, color=colors, alpha=0.55, label='accuracy')
ax.bar(x + 0.2, f1s, 0.4, color=colors, label='macro-F1')
for i, (a, f) in enumerate(zip(accs, f1s)):
    ax.text(i + 0.2, f + 0.01, f'{f:.2f}', ha='center', fontsize=6)
ax.set_xticks(x, labels, fontsize=5.8)
ax.set_ylabel('test score'); ax.set_ylim(0, 0.8)
ax.set_title('Classical models on HOG features (grey) vs CNNs (blue); light = accuracy, dark = macro-F1')
fig.tight_layout(); fig.savefig(f'{FIGS}/model_comparison.png'); plt.close(fig)

# ── Fig: tuning sensitivity ──
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
for r in base:
    if r['features'] != 'HOG-PCA':
        continue
    if r['model'] == 'Logistic regression':
        for cw in [None, 'balanced']:
            pts = sorted((s['params']['C'], s['val_macro_f1']) for s in r['search']
                         if s['params']['class_weight'] == cw)
            axes[0].semilogx(*zip(*pts), marker='o', ms=3, label=f'class_weight={cw}')
        axes[0].set_title('Logistic regression (HOG)'); axes[0].set_xlabel('C (inverse L2 strength)')
    if r['model'] == 'k-NN':
        for w in ['uniform', 'distance']:
            pts = sorted((s['params']['n_neighbors'], s['val_macro_f1']) for s in r['search']
                         if s['params']['weights'] == w)
            axes[1].plot(*zip(*pts), marker='o', ms=3, label=w)
        axes[1].set_title('k-NN (HOG)'); axes[1].set_xlabel('k')
    if r['model'] == 'Random forest':
        lab = [f"d={s['params']['max_depth']},f={s['params']['max_features']},"
               f"cw={'bal' if s['params']['class_weight'] else 'no'}" for s in r['search']]
        axes[2].barh(range(len(lab)), [s['val_macro_f1'] for s in r['search']], color='tab:green')
        axes[2].set_yticks(range(len(lab)), lab, fontsize=5)
        axes[2].set_title('Random forest (HOG)'); axes[2].set_xlabel('val macro-F1')
for a in axes[:2]:
    a.set_ylabel('val macro-F1'); a.legend(fontsize=6)
fig.tight_layout(); fig.savefig(f'{FIGS}/tuning_sensitivity.png'); plt.close(fig)

# ── Fig: CNN training curves ──
show = [t for t in ['small_plain_s0', 'small_full_s0', 'effb0_96_full_s0'] if t in cnn]
fig, axes = plt.subplots(1, len(show), figsize=(7.2, 2.3), squeeze=False)
for a, t in zip(axes[0], show):
    h = cnn[t]['r']['history']
    ep = [e['epoch'] for e in h]
    a.plot(ep, [e['train_acc'] for e in h], label='train acc (clean 5k subset)')
    a.plot(ep, [e['val_acc'] for e in h], label='val acc')
    a.plot(ep, [e['val_macro_f1'] for e in h], label='val macro-F1')
    a.axvline(cnn[t]['epoch'], ls='--', c='gray', lw=0.8)
    a.set_title(NICE.get(t.rsplit('_s', 1)[0], t).replace('\n', ' '))
    a.set_xlabel('epoch'); a.set_ylim(0.2, 1.0)
axes[0][0].set_ylabel('score'); axes[0][0].legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(f'{FIGS}/cnn_curves.png'); plt.close(fig)

# ── Fig: confusion matrix of best model (TTA) ──
cm = np.array(best['r']['test_tta']['confusion'], dtype=float)
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.6, 3.2))
im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, f'{cmn[i, j]:.2f}', ha='center', va='center', fontsize=6,
                color='white' if cmn[i, j] > 0.5 else 'black')
ax.set_xticks(range(7), CLASSES, rotation=45, ha='right'); ax.set_yticks(range(7), CLASSES)
ax.set_xlabel('predicted'); ax.set_ylabel('true')
ax.set_title('Selected model, test set (TTA)')
fig.tight_layout(); fig.savefig(f'{FIGS}/confusion_best.png'); plt.close(fig)
off = cmn.copy(); np.fill_diagonal(off, 0)
top = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:5], off.shape))[0]
S['top_confusions'] = [dict(true=CLASSES[i], pred=CLASSES[j], rate=float(cmn[i, j])) for i, j in top]

# ── Fig: per-class F1 ──
reps = [('RBF SVM (HOG)', next(r['per_class_f1'] for r in rows
                               if r['family'] == 'RBF SVM' and r['features'] == 'HOG-PCA'))]
for g in ['small_plain', 'small_full', 'effb0_96_full']:
    if g in cnn_summary:
        reps.append((NICE[g].replace('\n', ' '), cnn_summary[g]['per_class_f1']))
fig, ax = plt.subplots(figsize=(7.2, 2.3))
w = 0.8 / len(reps)
for k, (n, pc) in enumerate(reps):
    ax.bar(np.arange(7) + (k - len(reps) / 2 + 0.5) * w, [pc[c] for c in CLASSES], w, label=n)
ax.set_xticks(range(7), CLASSES); ax.set_ylabel('test F1'); ax.set_ylim(0, 1)
ax.legend(fontsize=6, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.tight_layout(); fig.savefig(f'{FIGS}/per_class_f1.png'); plt.close(fig)

# ── Fig: most confident errors of the best model ──
probs = best['probs']; pred = probs.argmax(1); conf = probs.max(1)
err = np.where(pred != yte)[0]
err = err[np.argsort(-conf[err])][:12]
fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.6))
for a, i in zip(axes.ravel(), err):
    a.imshow(d['x_test'][i], cmap='gray'); a.axis('off')
    a.set_title(f'T:{CLASSES[yte[i]]}\nP:{CLASSES[pred[i]]} {conf[i]:.2f}', fontsize=6)
fig.tight_layout(h_pad=1.2); fig.savefig(f'{FIGS}/failures.png'); plt.close(fig)
S['n_errors_conf_gt_0.9'] = int(((pred != yte) & (conf > 0.9)).sum())

# ── Fig: dedup robustness ──
names, full, cl, du = [], [], [], []
for r in rows:
    if r['features'] == 'HOG-PCA' and r['clean'] and r['family'] in ('k-NN', 'Random forest',
                                                                    'RBF SVM', 'Logistic regression'):
        names.append({'Logistic regression': 'LogReg', 'Random forest': 'Rand. forest'}.get(
            r['family'], r['family']) + '\n(HOG)')
        full.append(r['test_acc']); cl.append(r['clean']['acc']); du.append(r['dup']['acc'])
for g in ['small_full', 'effb0_96_full']:
    if g in cnn_summary:
        names.append(NICE[g])
        full.append(cnn_summary[g]['test_acc'][0]); cl.append(cnn_summary[g]['clean_acc'][0])
        du.append(cnn_summary[g]['dup_acc'][0])
fig, ax = plt.subplots(figsize=(7.2, 2.4))
x = np.arange(len(names)); w = 0.27
ax.bar(x - w, du, w, label=f'test images duplicated in train (n={S["n_test_dup"]})', color='tab:red')
ax.bar(x, full, w, label=f'full test (n={len(yte)})', color='tab:gray')
ax.bar(x + w, cl, w, label=f'de-duplicated test (n={S["n_test_clean"]})', color='tab:blue')
ax.set_xticks(x, names, fontsize=6.5); ax.set_ylabel('test accuracy'); ax.set_ylim(0, 1.0)
ax.legend(fontsize=6, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.tight_layout(); fig.savefig(f'{FIGS}/dedup_robustness.png'); plt.close(fig)

save_json(S, 'summary.json')
print('best by val:', best_tag)
for g, v in cnn_summary.items():
    print(f'{g:22s} n={v["n_seeds"]} val_f1={v["val_f1"][0]:.4f} test acc={v["test_acc"][0]:.4f}'
          f'±{v["test_acc"][1]:.4f} f1={v["test_f1"][0]:.4f}±{v["test_f1"][1]:.4f} '
          f'TTA acc={v["tta_acc"][0]:.4f} f1={v["tta_f1"][0]:.4f} clean acc={v["clean_acc"][0]:.4f}')
for r in rows:
    print(f'{r["name"]:38s} acc={r["test_acc"]:.4f} f1={r["test_f1"]:.4f} '
          f'clean={r["clean"]["acc"] if r["clean"] else None}')
