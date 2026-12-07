# CS 6375 experiments: facial-expression classification on FER2013

Everything in `project_report.pdf` is produced by the scripts in this folder.

## 1. Environment

Python 3.12 (3.13+ may lack wheels for some packages). From the project root:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r experiments/requirements-experiments.txt
```

Hardware used: Apple M1 Pro (16 GB), PyTorch MPS backend. CUDA or CPU also work
(`cnn.py` picks MPS > CUDA > CPU); CPU-only CNN training is roughly 10x slower.

## 2. Data

FER2013, Kaggle image-folder release `msambare/fer2013` (28,709 train / 7,178 test
48x48 grayscale JPEGs, 7 classes). No account is needed for the download below.

```bash
.venv/bin/python -c "import kagglehub; print(kagglehub.dataset_download('msambare/fer2013'))"
export FER_DIR=<the path printed above>
```

Alternatively place the folders at `data/fer2013/{train,test}/<class>/`. Both the
Kaggle class names (`disgust`, `fear`, `surprise`) and the longer names
(`disgusted`, `fearful`, `surprised`) are accepted.

## 3. Reproduce the results (run from `experiments/`)

| Step | Command | Output | Time (M1 Pro) |
|---|---|---|---|
| Fixed split + cache | run automatically by every script | `cache/fer2013_split.npz` | 10 s |
| EDA | `../.venv/bin/python eda.py` | `results/eda.json`, `figures/eda_*.png` | ~5 min |
| Classical baselines + grid search | `../.venv/bin/python baselines.py` | `results/baselines.json`, `results/baseline_pred_*.npy` | ~30 min |
| CNN suite (ablation, seeds, pretrained) | `bash run_cnn_suite.sh` | `results/cnn_<tag>.json` | ~2 h |
| HOG feature importance (random forest) | `../.venv/bin/python importance.py` | `results/importance.json`, `figures/hog_importance.png` | ~2 min |
| Tables and figures | `../.venv/bin/python analyze.py` | `results/summary.json`, `figures/*.png` | 1 min |
| Report PDF | `../.venv/bin/python build_report.py` | `../project_report.pdf` | 5 s |

## 4. Protocol and seeds

* The official `train` folder is split once into 90% train / 10% validation,
  stratified by class, `random_state=42` (`common.py`). The official `test` folder is
  only used for the final evaluation of each selected model.
* Feature scaling and PCA are fit on the train split only (`baselines.py`).
* Hyperparameters (classical models) and the stopping epoch (CNNs) are selected by
  **validation macro-F1**.
* CNN seeds are passed with `--seed`; the suite runs seeds 0, 1, 2 for the two main
  configurations. GPU kernels on MPS are not bit-deterministic, so reruns can differ
  in the third decimal place.

## 5. Files

| File | Purpose |
|---|---|
| `common.py` | data loading, fixed split, duplicate hashing, metric helper |
| `eda.py` | exploratory data analysis |
| `baselines.py` | HOG / pixel-PCA features, 7 classical model families, grid search |
| `cnn.py` | CNN training (scratch CNN, ResNet-18, EfficientNet-B0) with recipe switches |
| `run_cnn_suite.sh` | the exact list of CNN runs in the report |
| `importance.py` | random-forest importance of HOG blocks (which face regions matter) |
| `analyze.py` | aggregates all results into tables and figures |
| `build_report.py`, `report_text.py`, `report_results.py` | build `project_report.pdf`; every number is read from `results/*.json` |
