"""Classical ML baselines for FER2013 with systematic hyperparameter search.

Feature sets (fit on the TRAIN split only, then applied to val/test):
  * pix-PCA : raw pixels / 255 -> StandardScaler -> PCA(100)
  * HOG-PCA : HOG(9 orient., 6x6 cells, 2x2 blocks; 1764-d) -> StandardScaler -> PCA(200)

Models: majority class, logistic regression, linear SVM, RBF SVM, k-NN,
random forest, histogram gradient boosting.

Tuning: exhaustive grid per model; every grid point is fit on TRAIN and scored on
the fixed VALIDATION split by macro-F1 (selection metric). The best setting is
refit on TRAIN and evaluated once on TEST. RBF-SVM grid points are scored after
fitting on a stratified 8,000-image subsample (cost is O(n^2)); the selected
setting is then refit on the full TRAIN split.

Run:  .venv/bin/python experiments/baselines.py
"""
import time

import numpy as np
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from common import RESULTS, SEED, load_fer, metrics, save_json

d = load_fer()


def hog_feats(X):
    return np.stack([hog(im, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2))
                     for im in X]).astype(np.float32)


def build_features(kind):
    t0 = time.time()
    if kind == 'pix-PCA':
        f = lambda X: (X.reshape(len(X), -1) / 255.0).astype(np.float32)
        n_comp = 100
    else:
        f = hog_feats
        n_comp = 200
    tr, va, te = f(d['x_train']), f(d['x_val']), f(d['x_test'])
    sc = StandardScaler().fit(tr)                      # fit on train only
    pca = PCA(n_components=n_comp, random_state=SEED).fit(sc.transform(tr))
    T = lambda Z: pca.transform(sc.transform(Z)).astype(np.float32)
    print(f'{kind}: {tr.shape[1]}-d -> {n_comp}-d PCA '
          f'({pca.explained_variance_ratio_.sum():.3f} var) in {time.time() - t0:.1f}s')
    return T(tr), T(va), T(te)


MODELS = {
    'Majority class': (lambda **p: DummyClassifier(strategy='most_frequent'), {}),
    'Logistic regression': (
        lambda **p: LogisticRegression(max_iter=2000, **p),
        {'C': [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0], 'class_weight': [None, 'balanced']}),
    'Linear SVM': (
        lambda **p: LinearSVC(dual=False, max_iter=5000, **p),
        {'C': [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0], 'class_weight': [None, 'balanced']}),
    'k-NN': (
        lambda **p: KNeighborsClassifier(n_jobs=-1, **p),
        {'n_neighbors': [1, 5, 15, 31], 'weights': ['uniform', 'distance']}),
    'Random forest': (
        lambda **p: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED, **p),
        {'max_depth': [20, None], 'max_features': ['sqrt', 0.2],
         'class_weight': [None, 'balanced_subsample']}),
    'Gradient boosting (HGB)': (
        lambda **p: HistGradientBoostingClassifier(max_iter=300, random_state=SEED,
                                                   early_stopping=False, **p),
        {'learning_rate': [0.05, 0.15], 'max_leaf_nodes': [31, 63],
         'l2_regularization': [0.0, 1.0]}),
    'RBF SVM': (
        lambda **p: SVC(kernel='rbf', **p),
        {'C': [1.0, 10.0, 100.0], 'gamma': ['scale', 0.5 / 200], 'class_weight': [None, 'balanced']}),
}

# `--only "RBF SVM"` re-runs just the named model(s) and merges them into baselines.json.
import argparse  # noqa: E402
import json  # noqa: E402
_ap = argparse.ArgumentParser()
_ap.add_argument('--only', nargs='*', default=None)
ONLY = _ap.parse_args().only

# Which models run on which feature set (raw pixels: a cheaper subset to measure
# the effect of feature engineering).
PLAN = {
    'HOG-PCA': list(MODELS),
    'pix-PCA': ['Majority class', 'Logistic regression', 'Random forest', 'k-NN'],
}

results = []
if ONLY:
    PLAN = {f: [m for m in ms if m in ONLY] for f, ms in PLAN.items()}
    results = [r for r in json.load(open(f'{RESULTS}/baselines.json')) if r['model'] not in ONLY]
for feat in [f for f in ['pix-PCA', 'HOG-PCA'] if PLAN[f]]:
    Xtr, Xva, Xte = build_features(feat)
    ytr, yva, yte = d['y_train'], d['y_val'], d['y_test']
    sub_idx, _ = train_test_split(np.arange(len(ytr)), train_size=8000, stratify=ytr,
                                  random_state=SEED)
    for name in PLAN[feat]:
        make, grid = MODELS[name]
        search = []
        tune_X, tune_y = (Xtr[sub_idx], ytr[sub_idx]) if name == 'RBF SVM' else (Xtr, ytr)
        for params in ParameterGrid(grid):
            t0 = time.time()
            m = make(**params).fit(tune_X, tune_y)
            fit_s = time.time() - t0
            f1 = f1_score(yva, m.predict(Xva), average='macro')
            search.append(dict(params=params, val_macro_f1=float(f1), fit_seconds=fit_s))
            print(f'  [{feat}] {name} {params} val macro-F1={f1:.4f} ({fit_s:.1f}s)', flush=True)
        best = max(search, key=lambda r: r['val_macro_f1'])
        t0 = time.time()
        m = make(**best['params']).fit(Xtr, ytr)
        fit_s = time.time() - t0
        t0 = time.time()
        pred = m.predict(Xte)
        pred_s = time.time() - t0
        val_pred = m.predict(Xva)
        r = dict(model=name, features=feat, best_params=best['params'],
                 grid_size=len(search), search=search,
                 val=metrics(yva, val_pred), test=metrics(yte, pred),
                 final_fit_seconds=fit_s, test_predict_seconds=pred_s)
        results.append(r)
        np.save(f'{RESULTS}/baseline_pred_{feat}_{name.split(" (")[0].replace(" ", "_")}.npy', pred)
        print(f'==> [{feat}] {name}: best {best["params"]} | test acc={r["test"]["accuracy"]:.4f} '
              f'macro-F1={r["test"]["macro_f1"]:.4f} | fit {fit_s:.1f}s', flush=True)
        save_json(results, 'baselines.json')
