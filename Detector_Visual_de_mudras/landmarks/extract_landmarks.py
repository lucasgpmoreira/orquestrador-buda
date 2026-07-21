"""
Extract hand-landmark feature vectors from the Mudra dataset using MediaPipe.

For each image we detect up to 2 hands. Each hand contributes 21 (x, y, z)
landmarks. We build a FIXED-SIZE feature vector with two slots (one per
handedness) so that one- and two-handed mudras share the same layout:

    per hand slot (66 values):
        [ presence(1), center_x, center_y(2), 21*(x,y,z) normalized (63) ]
    full vector = right_slot(66) + left_slot(66) = 132

Normalization per hand:
    - translate so the wrist (landmark 0) is the origin -> position-invariant
    - scale by |wrist -> middle-finger MCP| -> scale-invariant
The hand 'center' (mean x,y in image space, 0..1) is kept un-normalized so the
RELATIVE position of the two hands (and where the hand sits) is preserved.

Outputs landmarks.npz with:
    X        (N, 132) float32 features
    y        (N,)     int   class indices
    groups   (N,)     int   original-image id (for leak-free splitting)
    classes  list of class names
    n_hands  (N,)     int   how many hands were detected (0/1/2)
"""

import os
import glob
import re
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)                     # repo root: shared data + model
TRAIN_DIR = os.path.join(ROOT, "train")
MODEL_PATH = os.path.join(ROOT, "hand_landmarker.task")
EXTS = (".jpg", ".jpeg", ".png", ".bmp")
PER_HAND = 66           # 1 presence + 2 center + 63 landmark coords
FEAT_DIM = PER_HAND * 2  # right slot + left slot
MID_MCP = 9             # landmark used as scale reference


def normalize_hand(landmarks):
    """landmarks: (21,3) array in image-normalized coords -> 66-value slot."""
    lm = np.asarray(landmarks, dtype=np.float32)
    center = lm[:, :2].mean(axis=0)            # where the hand is (0..1)
    rel = lm - lm[0]                           # wrist-relative
    scale = np.linalg.norm(rel[MID_MCP])
    if scale > 1e-6:
        rel = rel / scale
    return np.concatenate([[1.0], center, rel.flatten()]).astype(np.float32)


def group_id_from_name(filename):
    """Strip the _aug_* suffix so all variants of one photo share a group."""
    base = os.path.splitext(filename)[0]
    return re.sub(r"_aug_[a-z0-9]+$", "", base)


def build_feature(hand_landmarks, handedness):
    """Turn a HandLandmarker result into the fixed 132-value feature vector.

    Returns (feature_vector, n_hands). Used by both extraction and inference
    so the layout/normalization can never drift between train and predict.
    """
    feat = np.zeros(FEAT_DIM, dtype=np.float32)
    n = 0
    if not hand_landmarks:
        return feat, n
    used_slots = set()
    for hand_lms, handed in zip(hand_landmarks, handedness):
        label = handed[0].category_name  # 'Left' or 'Right'
        slot = 0 if label == "Right" else 1
        if slot in used_slots:               # both same label
            slot = 1 - slot
        if slot in used_slots:
            continue
        used_slots.add(slot)
        coords = [[p.x, p.y, p.z] for p in hand_lms]
        feat[slot * PER_HAND:(slot + 1) * PER_HAND] = normalize_hand(coords)
        n += 1
    return feat, n


def main():
    image_paths = []
    for class_dir in sorted(glob.glob(os.path.join(TRAIN_DIR, "*"))):
        if not os.path.isdir(class_dir):
            continue
        for path in sorted(glob.glob(os.path.join(class_dir, "*"))):
            if os.path.splitext(path)[1].lower() in EXTS:
                image_paths.append(path)

    classes = sorted({os.path.basename(os.path.dirname(p)) for p in image_paths})
    class_to_idx = {c: i for i, c in enumerate(classes)}

    groups_seen = {}
    X, y, groups, n_hands_list = [], [], [], []
    stats = {0: 0, 1: 0, 2: 0}

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
    )
    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        for path in image_paths:
            cls = os.path.basename(os.path.dirname(path))
            img = cv2.imread(path)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = detector.detect(mp_image)

            feat, n = build_feature(res.hand_landmarks, res.handedness)
            stats[n] = stats.get(n, 0) + 1
            if n == 0:
                continue  # no hand -> unusable sample, skip

            gname = group_id_from_name(os.path.basename(path))
            gid = groups_seen.setdefault(gname, len(groups_seen))

            X.append(feat)
            y.append(class_to_idx[cls])
            groups.append(gid)
            n_hands_list.append(n)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    groups = np.array(groups, dtype=np.int64)
    n_hands_arr = np.array(n_hands_list, dtype=np.int64)

    out_path = os.path.join(os.path.dirname(__file__), "landmarks.npz")
    np.savez(out_path, X=X, y=y, groups=groups,
             classes=np.array(classes), n_hands=n_hands_arr)

    print(f"Images processed: {len(image_paths)}")
    print(f"  hands detected -> 0: {stats.get(0,0)}  1: {stats.get(1,0)}  2: {stats.get(2,0)}")
    print(f"Usable samples : {len(X)}  (feature dim {FEAT_DIM})")
    print(f"Classes        : {classes}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
