"""CNN experiments on FER2013 under the shared train/val/test protocol.

The epoch is selected by VALIDATION macro-F1, and the test split is evaluated
exactly once, at the selected epoch.

Architectures
  small   : 4-block CNN trained from scratch on 48x48 input (~1.2M params)
  resnet18: ImageNet-pretrained ResNet-18, fine-tuned (input upsampled)
  effb0   : ImageNet-pretrained EfficientNet-B0, fine-tuned (input upsampled)

Training-recipe switches (used for the ablation study)
  --aug      flips, random affine (rot +-15 deg, translate 10%, scale 0.9-1.1),
             brightness/contrast jitter, random erasing (p=0.25)
  --cw       inverse-frequency class weights in the loss
  --ls X     label smoothing epsilon
  --mixup    Mixup (alpha=0.2) on 50% of batches

Examples
  .venv/bin/python experiments/cnn.py --arch small --epochs 30 --seed 0 --tag small_plain
  .venv/bin/python experiments/cnn.py --arch small --aug --cw --ls 0.1 --mixup --seed 0 --tag small_full
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from common import CLASSES, RESULTS, load_fer, metrics

p = argparse.ArgumentParser()
p.add_argument('--arch', default='small', choices=['small', 'resnet18', 'effb0'])
p.add_argument('--size', type=int, default=48, help='input resolution')
p.add_argument('--epochs', type=int, default=30)
p.add_argument('--bs', type=int, default=128)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--wd', type=float, default=1e-4)
p.add_argument('--aug', action='store_true')
p.add_argument('--cw', action='store_true')
p.add_argument('--ls', type=float, default=0.0)
p.add_argument('--mixup', action='store_true')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--tag', required=True)
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = torch.device('mps' if torch.backends.mps.is_available()
                   else 'cuda' if torch.cuda.is_available() else 'cpu')

# ── Data: whole split lives on the device as float tensors in [-1, 1] ──
d = load_fer()
to_t = lambda x: (torch.from_numpy(x).float().div(255).sub(0.5).div(0.5)).unsqueeze(1)
Xtr, Xva, Xte = to_t(d['x_train']).to(dev), to_t(d['x_val']).to(dev), to_t(d['x_test']).to(dev)
ytr = torch.from_numpy(d['y_train']).to(dev)
yva, yte = d['y_val'], d['y_test']


def augment(x):
    """Per-sample GPU augmentation: flip + affine + jitter + random erasing."""
    n = x.size(0)
    flip = (torch.rand(n, device=dev) < 0.5).float() * -2 + 1          # -1 => flip
    ang = (torch.rand(n, device=dev) * 30 - 15) * math.pi / 180
    sc = torch.rand(n, device=dev) * 0.2 + 0.9
    tx, ty = (torch.rand(2, n, device=dev) * 0.4 - 0.2)                # +-10% of width
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='border', align_corners=False)
    b = (torch.rand(n, 1, 1, 1, device=dev) * 0.6 - 0.3)               # brightness
    c = (torch.rand(n, 1, 1, 1, device=dev) * 0.4 + 0.8)               # contrast
    m = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - m) * c + m + b).clamp(-1, 1)
    # random erasing: one rectangle covering 2-15% of the image, p=0.25
    H = x.size(-1)
    area = torch.rand(n, device=dev) * 0.13 + 0.02
    side = (area.sqrt() * H).long().clamp(min=1)
    y0 = (torch.rand(n, device=dev) * (H - side)).long()
    x0 = (torch.rand(n, device=dev) * (H - side)).long()
    ar = torch.arange(H, device=dev)
    rows = (ar[None] >= y0[:, None]) & (ar[None] < (y0 + side)[:, None])
    cols = (ar[None] >= x0[:, None]) & (ar[None] < (x0 + side)[:, None])
    mask = (rows[:, :, None] & cols[:, None, :]) & (torch.rand(n, 1, 1, device=dev) < 0.25)
    return x.masked_fill(mask[:, None], 0.0)


class SmallCNN(nn.Module):
    def __init__(self, nc=7):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2), nn.Dropout(0.1))
        self.f = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4),
                                  nn.Linear(256, nc))

    def forward(self, x):
        return self.head(self.f(x))


class Pretrained(nn.Module):
    def __init__(self, arch, size, nc=7):
        super().__init__()
        self.size = size
        if arch == 'resnet18':
            self.m = tvm.resnet18(weights='IMAGENET1K_V1')
            self.m.fc = nn.Linear(self.m.fc.in_features, nc)
        else:
            self.m = tvm.efficientnet_b0(weights='IMAGENET1K_V1')
            self.m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, nc))

    def forward(self, x):
        if x.size(-1) != self.size:
            x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        return self.m(x.repeat(1, 3, 1, 1))


model = (SmallCNN() if args.arch == 'small' else Pretrained(args.arch, args.size)).to(dev)
n_params = sum(p.numel() for p in model.parameters())

counts = np.bincount(d['y_train'], minlength=7)
cw = torch.tensor(counts.sum() / (7 * counts), dtype=torch.float32, device=dev) if args.cw else None
crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=args.ls)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
steps = args.epochs * math.ceil(len(ytr) / args.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)


@torch.no_grad()
def predict(X, tta=False):
    model.eval()
    out = []
    for i in range(0, len(X), 512):
        xb = X[i:i + 512]
        lo = model(xb)
        if tta:
            lo = (lo + model(torch.flip(xb, dims=[3]))) / 2
        out.append(lo.float().cpu())
    return torch.cat(out)


hist = []
best = dict(f1=-1)
t_start = time.time()
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(len(ytr), device=dev)
    tot, n = 0.0, 0
    t0 = time.time()
    for i in range(0, len(perm), args.bs):
        idx = perm[i:i + args.bs]
        xb, yb = Xtr[idx], ytr[idx]
        if args.aug:
            xb = augment(xb)
        if args.mixup and np.random.rand() < 0.5:
            lam = float(np.random.beta(0.2, 0.2))
            j = torch.randperm(len(idx), device=dev)
            xb = lam * xb + (1 - lam) * xb[j]
            out = model(xb)
            loss = lam * crit(out, yb) + (1 - lam) * crit(out, yb[j])
        else:
            loss = crit(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tot += loss.item() * len(idx)
        n += len(idx)
    ep_s = time.time() - t0
    # train accuracy on a fixed 5k subset (clean images, no aug) to track overfitting
    tr_pred = predict(Xtr[:5000]).argmax(1).numpy()
    tr_acc = float((tr_pred == d['y_train'][:5000]).mean())
    lv = predict(Xva)
    vp = lv.argmax(1).numpy()
    v_loss = float(F.cross_entropy(lv, torch.from_numpy(yva)).item())
    m = metrics(yva, vp)
    hist.append(dict(epoch=ep + 1, train_loss=tot / n, train_acc=tr_acc, val_loss=v_loss,
                     val_acc=m['accuracy'], val_macro_f1=m['macro_f1'], seconds=ep_s))
    flag = ''
    if m['macro_f1'] > best['f1']:
        best = dict(f1=m['macro_f1'], epoch=ep + 1,
                    state={k: v.detach().clone() for k, v in model.state_dict().items()})
        flag = ' *'
    print(f'[{args.tag}] ep {ep + 1:2d} loss {tot / n:.4f} train {tr_acc:.3f} '
          f'val acc {m["accuracy"]:.4f} f1 {m["macro_f1"]:.4f} ({ep_s:.0f}s){flag}', flush=True)

# ── Final: restore val-selected epoch, evaluate test once (with and without TTA) ──
model.load_state_dict(best['state'])
lt = predict(Xte)
lt_tta = predict(Xte, tta=True)
lv_tta = predict(Xva, tta=True)
res = dict(
    tag=args.tag, args=vars(args), params=n_params, device=str(dev),
    selected_epoch=best['epoch'], total_seconds=time.time() - t_start, history=hist,
    val=metrics(yva, predict(Xva).argmax(1).numpy()),
    val_tta=metrics(yva, lv_tta.argmax(1).numpy()),
    test=metrics(yte, lt.argmax(1).numpy()),
    test_tta=metrics(yte, lt_tta.argmax(1).numpy()),
)
np.save(os.path.join(RESULTS, f'cnn_{args.tag}_test_probs.npy'),
        torch.softmax(lt_tta, 1).numpy())
with open(os.path.join(RESULTS, f'cnn_{args.tag}.json'), 'w') as f:
    json.dump(res, f, indent=1)
print(f'[{args.tag}] selected epoch {best["epoch"]} | test acc {res["test"]["accuracy"]:.4f} '
      f'f1 {res["test"]["macro_f1"]:.4f} | TTA acc {res["test_tta"]["accuracy"]:.4f} '
      f'f1 {res["test_tta"]["macro_f1"]:.4f}')
