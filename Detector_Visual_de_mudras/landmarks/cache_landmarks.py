"""
Run MediaPipe HandLandmarker ONCE over the whole dataset and cache the RAW
landmarks, so we can experiment with different feature engineerings without
paying the detection cost every time.

For each usable image we store, per detected hand:
    - raw 21x3 landmarks (image-normalized coords, z relative)
    - handedness label ('Left'/'Right')
    - hand center (mean x,y in image space)

Output: landmarks_raw.npz
    coords    (N, 2, 21, 3) float32   slot 0 = Right, slot 1 = Left (zeros if absent)
    present   (N, 2)        bool      which slots are filled
    centers   (N, 2, 2)     float32   per-slot hand center (x,y)
    y         (N,)          int
    groups    (N,)          int
    classes   list of names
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


def group_id_from_name(filename):
    base = os.path.splitext(filename)[0]
    return re.sub(r"_aug_[a-z0-9]+$", "", base)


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
    coords_list, present_list, centers_list = [], [], []
    y, groups, keys = [], [], []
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
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

            coords = np.zeros((2, 21, 3), dtype=np.float32)
            present = np.zeros(2, dtype=bool)
            centers = np.zeros((2, 2), dtype=np.float32)

            used = set()
            for hand_lms, handed in zip(res.hand_landmarks, res.handedness):
                label = handed[0].category_name
                slot = 0 if label == "Right" else 1
                if slot in used:
                    slot = 1 - slot
                if slot in used:
                    continue
                used.add(slot)
                lm = np.array([[p.x, p.y, p.z] for p in hand_lms], dtype=np.float32)
                coords[slot] = lm
                centers[slot] = lm[:, :2].mean(axis=0)
                present[slot] = True

            n = int(present.sum())
            stats[n] = stats.get(n, 0) + 1
            if n == 0:
                continue

            gname = group_id_from_name(os.path.basename(path))
            gid = groups_seen.setdefault(gname, len(groups_seen))

            coords_list.append(coords)
            present_list.append(present)
            centers_list.append(centers)
            y.append(class_to_idx[cls])
            groups.append(gid)
            base = os.path.splitext(os.path.basename(path))[0]
            keys.append(f"{cls}/{base}")

    out = os.path.join(HERE, "landmarks_raw.npz")
    np.savez(
        out,
        coords=np.array(coords_list, dtype=np.float32),
        present=np.array(present_list, dtype=bool),
        centers=np.array(centers_list, dtype=np.float32),
        y=np.array(y, dtype=np.int64),
        groups=np.array(groups, dtype=np.int64),
        classes=np.array(classes),
        keys=np.array(keys),
    )
    print(f"Images processed: {len(image_paths)}")
    print(f"  hands -> 0:{stats.get(0,0)}  1:{stats.get(1,0)}  2:{stats.get(2,0)}")
    print(f"Usable samples : {len(y)}")
    print(f"Saved raw landmarks -> {out}")


if __name__ == "__main__":
    main()
