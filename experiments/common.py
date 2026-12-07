"""Shared data loading and evaluation protocol for the CS 6375 experiments.

Protocol (used by every experiment so comparisons are like-for-like):
  * FER2013 image-folder release: data/fer2013/{train,test}/<class>/*.png, 48x48 grayscale.
  * The official `train` folder is split ONCE into train (90%) / validation (10%),
    stratified by class, with seed 42. The split indices are cached so every model
    sees exactly the same partitions.
  * All model selection (hyperparameters, early stopping, epoch choice) uses the
    validation split only. The official `test` folder is touched once per final model.
"""
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Dataset location: $FER_DIR if set, else data/fer2013 inside the project.
# The Kaggle release (msambare/fer2013) can be fetched with
#   python -c "import kagglehub; print(kagglehub.dataset_download('msambare/fer2013'))"
# and passed via FER_DIR=<printed path>.
DATA_DIR = os.environ.get('FER_DIR', os.path.join(ROOT, 'data', 'fer2013'))
# Kaggle uses 'disgust'/'fear'/'surprise'; some copies use 'disgusted'/'fearful'/'surprised'.
FOLDER_ALIASES = {'disgusted': 'disgust', 'fearful': 'fear', 'surprised': 'surprise'}
CACHE = os.path.join(ROOT, 'experiments', 'cache')
RESULTS = os.path.join(ROOT, 'experiments', 'results')
FIGS = os.path.join(ROOT, 'experiments', 'figures')
for d in (CACHE, RESULTS, FIGS):
    os.makedirs(d, exist_ok=True)

# Alphabetical order == torchvision ImageFolder order.
CLASSES = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
SEED = 42
VAL_FRACTION = 0.10


def _load_folder(split):
    xs, ys, paths = [], [], []
    for ci, c in enumerate(CLASSES):
        d = os.path.join(DATA_DIR, split, c)
        if not os.path.isdir(d):
            d = os.path.join(DATA_DIR, split, FOLDER_ALIASES.get(c, c))
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img = Image.open(os.path.join(d, f)).convert('L')
            if img.size != (48, 48):
                img = img.resize((48, 48))
            xs.append(np.asarray(img, dtype=np.uint8))
            ys.append(ci)
            paths.append(os.path.join(split, c, f))
    return np.stack(xs), np.array(ys, dtype=np.int64), paths


def load_fer():
    """Return dict with uint8 images (N,48,48) and int labels for train/val/test."""
    cache = os.path.join(CACHE, 'fer2013_split.npz')
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    x_full, y_full, p_full = _load_folder('train')
    x_test, y_test, p_test = _load_folder('test')
    idx = np.arange(len(y_full))
    tr_idx, va_idx = train_test_split(idx, test_size=VAL_FRACTION, stratify=y_full,
                                      random_state=SEED)
    data = dict(
        x_train=x_full[tr_idx], y_train=y_full[tr_idx],
        x_val=x_full[va_idx], y_val=y_full[va_idx],
        x_test=x_test, y_test=y_test,
        p_train=np.array(p_full)[tr_idx], p_val=np.array(p_full)[va_idx],
        p_test=np.array(p_test),
    )
    np.savez_compressed(cache, **data)
    print(f'Loaded FER2013 in {time.time() - t0:.1f}s and cached split to {cache}')
    return data


def image_hash(img):
    return hashlib.md5(img.tobytes()).hexdigest()


def metrics(y_true, y_pred):
    """Accuracy, macro-F1 (primary metric because of class imbalance), per-class report."""
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average='macro')),
        weighted_f1=float(f1_score(y_true, y_pred, average='weighted')),
        per_class=classification_report(y_true, y_pred, target_names=CLASSES,
                                        output_dict=True, zero_division=0),
        confusion=confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))).tolist(),
    )


def save_json(obj, name):
    path = os.path.join(RESULTS, name)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
    print(f'Saved {os.path.relpath(path, ROOT)}')
