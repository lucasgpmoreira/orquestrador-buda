"""
Build hand-focused crops for the CNN approach.

The raw photos are full-body shots, so feeding them whole to a CNN would teach
it the person/shirt/background instead of the gesture. We use MediaPipe to find
the hand(s), take the bounding box over ALL detected landmarks, pad it, make it
square, and save the crop. Two-handed mudras get a box covering both hands.

Output mirrors the dataset layout:  crops/<class>/<original_name>.jpg
The _aug_ suffix is preserved so grouped (leak-free) CV still works.
"""

import os
import glob
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRAIN_DIR = os.path.join(ROOT, "train")
MODEL_PATH = os.path.join(ROOT, "hand_landmarker.task")
OUT_DIR = os.path.join(HERE, "crops")
EXTS = (".jpg", ".jpeg", ".png", ".bmp")
MARGIN = 0.35          # pad the bbox by this fraction of its size
OUT_SIZE = 224


def crop_from_landmarks(img, hand_landmarks):
    """Square, padded crop covering all detected hands. None if no hands."""
    h, w = img.shape[:2]
    xs, ys = [], []
    for hand in hand_landmarks:
        for p in hand:
            xs.append(p.x * w)
            ys.append(p.y * h)
    if not xs:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    bw, bh = x1 - x0, y1 - y0
    side = max(bw, bh) * (1 + 2 * MARGIN)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx0 = int(round(cx - side / 2))
    sy0 = int(round(cy - side / 2))
    sx1 = int(round(cx + side / 2))
    sy1 = int(round(cy + side / 2))

    # Pad the source if the square spills outside the image.
    pad_l = max(0, -sx0)
    pad_t = max(0, -sy0)
    pad_r = max(0, sx1 - w)
    pad_b = max(0, sy1 - h)
    if pad_l or pad_t or pad_r or pad_b:
        img = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
        sx0 += pad_l; sx1 += pad_l; sy0 += pad_t; sy1 += pad_t
    crop = img[sy0:sy1, sx0:sx1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)


def main():
    image_paths = []
    for class_dir in sorted(glob.glob(os.path.join(TRAIN_DIR, "*"))):
        if not os.path.isdir(class_dir):
            continue
        for path in sorted(glob.glob(os.path.join(class_dir, "*"))):
            if os.path.splitext(path)[1].lower() in EXTS:
                image_paths.append(path)

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2, min_hand_detection_confidence=0.3,
    )
    saved, skipped = 0, 0
    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        for path in image_paths:
            cls = os.path.basename(os.path.dirname(path))
            img = cv2.imread(path)
            if img is None:
                skipped += 1
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            crop = crop_from_landmarks(img, res.hand_landmarks)
            if crop is None:
                skipped += 1
                continue
            out_cls = os.path.join(OUT_DIR, cls)
            os.makedirs(out_cls, exist_ok=True)
            name = os.path.splitext(os.path.basename(path))[0] + ".jpg"
            cv2.imwrite(os.path.join(out_cls, name), crop)
            saved += 1

    print(f"Crops saved: {saved}   skipped (no hand): {skipped}   -> {OUT_DIR}")


if __name__ == "__main__":
    main()
