#!/usr/bin/env bash
# Runs every CNN experiment reported in project_report.pdf (about 2 h on an Apple M1 Pro GPU).
# Usage (from the project root):  FER_DIR=<dataset path> bash experiments/run_cnn_suite.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
run() { echo ">>> $*"; $PY -u cnn.py "$@" 2>&1 | grep -E 'selected epoch|Error|Traceback' ; }

# Ablation of the training recipe on a CNN trained from scratch (48x48 input)
for s in 0 1 2; do run --arch small --epochs 30 --seed $s --tag small_plain_s$s; done
run --arch small --epochs 30 --seed 0 --aug --tag small_aug_s0
run --arch small --epochs 30 --seed 0 --aug --cw --tag small_aug_cw_s0
run --arch small --epochs 30 --seed 0 --aug --ls 0.1 --mixup --tag small_aug_ls_mix_s0
for s in 0 1 2; do run --arch small --epochs 30 --seed $s --aug --cw --ls 0.1 --mixup --tag small_full_s$s; done

# ImageNet-pretrained backbones, full recipe, 96x96 input
run --arch resnet18 --size 96 --epochs 20 --bs 64 --lr 3e-4 --seed 0 --aug --cw --ls 0.1 --mixup --tag resnet18_96_full_s0
run --arch effb0    --size 96 --epochs 20 --bs 64 --lr 3e-4 --seed 0 --aug --cw --ls 0.1 --mixup --tag effb0_96_full_s0
echo "SUITE DONE"
