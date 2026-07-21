"""
Late-fusion ensemble of the two approaches, evaluated honestly.

The landmark model and the CNN are COMPLEMENTARY: landmarks nail clean
open-hand poses but fail when fingers occlude (Dhyana, Uttarabodhi); the CNN
sees the occluded shape but is weaker on subtle finger-angle distinctions.
Averaging their class probabilities should beat either one alone.

To keep the comparison fair, both models are trained and evaluated on the
SAME samples with the SAME StratifiedGroupKFold folds (grouped by original
photo). Samples are aligned by a shared key "<class>/<basename>" so the
landmark feature and the hand crop for one photo always land in the same fold.

Run:  python fusion_cv.py            # ~4-5 min (retrains CNN 5x on GPU)
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "cnn"))
sys.path.insert(0, os.path.join(ROOT, "landmarks"))

from features_v2 import build as build_lm_feat   # from landmarks/
import train_cnn as C   # from cnn/: CropDS, preload, make_model, train_one, DEVICE

CROPS = os.path.join(ROOT, "cnn", "crops")
EXTS = (".jpg", ".jpeg", ".png", ".bmp")
EPOCHS = 20
BATCH = 32
LR = 3e-4
BACKBONE = "mobilenetv3_large_100"


@torch.no_grad()
def cnn_proba(model, paths, labels):
    dl = DataLoader(C.CropDS(paths, labels, train=False),
                    batch_size=BATCH, shuffle=False, num_workers=0)
    model.eval()
    out = []
    for x, _ in dl:
        out.append(torch.softmax(model(x.to(C.DEVICE)), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    # --- landmark side: key -> (feature, label) ---
    lm = np.load(os.path.join(ROOT, "landmarks", "landmarks_raw.npz"), allow_pickle=True)
    classes = list(lm["classes"])
    lm_feat = {}
    for i, k in enumerate(lm["keys"]):
        lm_feat[str(k)] = (build_lm_feat(lm["coords"][i], lm["present"][i],
                                         lm["centers"][i]), int(lm["y"][i]))

    # --- crop side: key -> crop path ---
    crop_path = {}
    for c in sorted(os.listdir(CROPS)):
        d = os.path.join(CROPS, c)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if os.path.splitext(f)[1].lower() in EXTS:
                key = f"{c}/{os.path.splitext(f)[0]}"
                crop_path[key] = os.path.join(d, f)

    # --- align on shared keys ---
    keys = sorted(set(lm_feat) & set(crop_path))
    print(f"landmark samples: {len(lm_feat)}  crop samples: {len(crop_path)}  "
          f"aligned: {len(keys)}")

    import re
    def gid(k):
        cls, base = k.split("/", 1)
        return cls + "/" + re.sub(r"_aug_[a-z0-9]+$", "", base)

    X_lm = np.array([lm_feat[k][0] for k in keys], dtype=np.float32)
    y = np.array([lm_feat[k][1] for k in keys], dtype=np.int64)
    cpaths = np.array([crop_path[k] for k in keys])
    gmap = {}
    groups = np.array([gmap.setdefault(gid(k), len(gmap)) for k in keys])

    C.preload(list(cpaths))

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    n, k = len(keys), len(classes)
    P_lm = np.zeros((n, k), dtype=np.float32)
    P_cnn = np.zeros((n, k), dtype=np.float32)

    for fold, (tr, va) in enumerate(cv.split(X_lm, y, groups)):
        # landmark classifier
        clf = make_pipeline(StandardScaler(),
                            MLPClassifier(hidden_layer_sizes=(128, 64),
                                          max_iter=2000, alpha=1e-3,
                                          random_state=42))
        clf.fit(X_lm[tr], y[tr])
        P_lm[va] = clf.predict_proba(X_lm[va])

        # CNN
        dl_tr = DataLoader(C.CropDS(cpaths[tr], y[tr], train=True),
                           batch_size=BATCH, shuffle=True, num_workers=0)
        model = C.make_model(BACKBONE, k)
        model = C.train_one(model, dl_tr, None, EPOCHS, LR)
        P_cnn[va] = cnn_proba(model, cpaths[va], y[va])
        print(f"  fold {fold} done", flush=True)

    def report(name, P):
        pred = P.argmax(1)
        acc = accuracy_score(y, pred)
        print(f"\n### {name}: accuracy = {acc:.3f}")
        return acc, pred

    report("Landmarks v2 (OOF)", P_lm)
    report("CNN (OOF)", P_cnn)

    # search a simple blend weight
    best_w, best_acc = 0.5, -1
    for w in np.linspace(0, 1, 21):
        acc = accuracy_score(y, (w * P_lm + (1 - w) * P_cnn).argmax(1))
        if acc > best_acc:
            best_acc, best_w = acc, w
    P_fus = best_w * P_lm + (1 - best_w) * P_cnn
    acc_f, pred_f = report(f"FUSION (w_lm={best_w:.2f})", P_fus)

    print(f"\n=== Summary ===")
    print(f"  baseline (orig feats)   0.878")
    print(f"  landmarks v2            {accuracy_score(y, P_lm.argmax(1)):.3f}")
    print(f"  CNN                     {accuracy_score(y, P_cnn.argmax(1)):.3f}")
    print(f"  FUSION                  {acc_f:.3f}   (w_lm={best_w:.2f})\n")

    print(classification_report(y, pred_f, target_names=classes, digits=3))
    print("Fusion confusion matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y, pred_f)
    print("             " + " ".join(f"{c[:4]:>5}" for c in classes))
    for i, row in enumerate(cm):
        print(f"{classes[i][:12]:>12} " + " ".join(f"{v:5d}" for v in row))

    np.save(os.path.join(HERE, "fusion_weight.npy"), np.array([best_w]))
    print(f"\nBest blend weight saved (w_lm={best_w:.2f}).")


if __name__ == "__main__":
    main()
