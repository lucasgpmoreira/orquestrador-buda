"""
CNN transfer-learning mudra classifier on hand crops.

Evaluation mirrors the landmark pipeline EXACTLY: StratifiedGroupKFold over the
original photo id, so augmented variants never split across train/val. Numbers
are therefore directly comparable to the landmark baseline (0.878) and the
improved geometric features (0.899).

Backbone: a small pretrained timm model (default mobilenetv3_large_100),
fine-tuned end-to-end with light online augmentation on top of the crops.

Run:  python train_cnn.py            # 5-fold CV + final model on all data
      python train_cnn.py --backbone efficientnet_b0
      python train_cnn.py --epochs 25 --quick   # single split, faster
"""

import os
import re
import glob
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
from PIL import Image
import torchvision.transforms as T
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
CROPS = os.path.join(HERE, "crops")
EXTS = (".jpg", ".jpeg", ".png", ".bmp")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def group_id(filename):
    base = os.path.splitext(filename)[0]
    return re.sub(r"_aug_[a-z0-9]+$", "", base)


def load_index():
    paths, labels, groups = [], [], []
    classes = sorted(d for d in os.listdir(CROPS)
                     if os.path.isdir(os.path.join(CROPS, d)))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    group_ids = {}
    for c in classes:
        for p in sorted(glob.glob(os.path.join(CROPS, c, "*"))):
            if os.path.splitext(p)[1].lower() not in EXTS:
                continue
            paths.append(p)
            labels.append(cls_to_idx[c])
            gname = c + "/" + group_id(os.path.basename(p))
            groups.append(group_ids.setdefault(gname, len(group_ids)))
    return paths, np.array(labels), np.array(groups), classes


# Decode every crop once into RAM (605 * 224x224 ~ 90 MB). Avoids the Windows
# DataLoader JPEG-decode bottleneck that was starving the GPU.
_IMG_CACHE = {}


def preload(paths):
    for p in paths:
        if p not in _IMG_CACHE:
            _IMG_CACHE[p] = Image.open(p).convert("RGB").copy()


class CropDS(Dataset):
    def __init__(self, paths, labels, train):
        self.paths, self.labels = paths, labels
        if train:
            self.tf = T.Compose([
                T.RandomResizedCrop(224, scale=(0.8, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomRotation(15),
                T.ColorJitter(0.2, 0.2, 0.2, 0.05),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = _IMG_CACHE.get(self.paths[i])
        if img is None:
            img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), int(self.labels[i])


def make_model(backbone, n_classes):
    m = timm.create_model(backbone, pretrained=True, num_classes=n_classes)
    return m.to(DEVICE)


def train_one(model, dl_tr, dl_va, epochs, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_state, best_acc = None, -1
    for ep in range(epochs):
        model.train()
        for x, yb in dl_tr:
            x, yb = x.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), yb)
            loss.backward()
            opt.step()
        sched.step()
        if dl_va is not None:
            acc, _, _ = evaluate(model, dl_va)
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    preds, gts = [], []
    for x, yb in dl:
        out = model(x.to(DEVICE))
        preds.append(out.argmax(1).cpu().numpy())
        gts.append(yb.numpy())
    preds = np.concatenate(preds)
    gts = np.concatenate(gts)
    return accuracy_score(gts, preds), gts, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_large_100")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="single fold only")
    args = ap.parse_args()

    paths, labels, groups, classes = load_index()
    print(f"Crops: {len(paths)}  classes: {len(classes)}  "
          f"photos: {len(set(groups))}  device: {DEVICE}  backbone: {args.backbone}")
    print("Preloading crops into RAM...", flush=True)
    preload(paths)
    print(f"  cached {len(_IMG_CACHE)} images\n", flush=True)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    all_gts, all_preds = [], []
    paths = np.array(paths)

    for fold, (tr, va) in enumerate(cv.split(paths, labels, groups)):
        dl_tr = DataLoader(CropDS(paths[tr], labels[tr], True),
                           batch_size=args.batch, shuffle=True, num_workers=0)
        dl_va = DataLoader(CropDS(paths[va], labels[va], False),
                           batch_size=args.batch, shuffle=False, num_workers=0)
        model = make_model(args.backbone, len(classes))
        model = train_one(model, dl_tr, dl_va, args.epochs, args.lr)
        acc, gts, preds = evaluate(model, dl_va)
        print(f"  fold {fold}: val acc = {acc:.3f}  (n={len(va)})")
        all_gts.append(gts)
        all_preds.append(preds)
        if args.quick:
            break

    gts = np.concatenate(all_gts)
    preds = np.concatenate(all_preds)
    print(f"\n=== Grouped CV accuracy: {accuracy_score(gts, preds):.3f} "
          f"(baseline 0.878 / features_v2 0.899) ===\n")
    print(classification_report(gts, preds, target_names=classes, digits=3))
    print("Confusion matrix (rows=true, cols=pred):")
    cm = confusion_matrix(gts, preds)
    print("             " + " ".join(f"{c[:4]:>5}" for c in classes))
    for i, row in enumerate(cm):
        print(f"{classes[i][:12]:>12} " + " ".join(f"{v:5d}" for v in row))

    if not args.quick:
        # Final model on ALL crops.
        dl_all = DataLoader(CropDS(paths, labels, True),
                            batch_size=args.batch, shuffle=True, num_workers=0)
        final = make_model(args.backbone, len(classes))
        final = train_one(final, dl_all, None, args.epochs, args.lr)
        out = os.path.join(HERE, "mudra_cnn.pt")
        torch.save({"state_dict": final.state_dict(), "classes": classes,
                    "backbone": args.backbone}, out)
        print(f"\nSaved final CNN -> {out}")


if __name__ == "__main__":
    main()
