"""
Quintuple the Mudra dataset (original + 4 variants) using 3D rotations.

For every image in train/<class>/ it writes 4 augmented copies alongside
the original, each with a descriptive suffix and a black background fill:
    _aug_y35    yaw  +35 deg  (turned right around the vertical Y axis)
    _aug_ym35   yaw  -35 deg  (turned left)
    _aug_p30    pitch +30 deg (tilted, seen from above)
    _aug_pm30   pitch -30 deg (tilted, seen from below)
"""

import os
import glob
import cv2
from perspective3d import rotate_3d

TRAIN_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "train")
EXTS = (".jpg", ".jpeg", ".png", ".bmp")
BG = (0, 0, 0)
FOV = 50.0

VARIANTS = [
    ("y35",  dict(yaw_deg=35.0,  pitch_deg=0.0)),
    ("ym35", dict(yaw_deg=-35.0, pitch_deg=0.0)),
    ("p30",  dict(yaw_deg=0.0,   pitch_deg=30.0)),
    ("pm30", dict(yaw_deg=0.0,   pitch_deg=-30.0)),
]

count = 0
for class_dir in sorted(glob.glob(os.path.join(TRAIN_DIR, "*"))):
    if not os.path.isdir(class_dir):
        continue
    for path in sorted(glob.glob(os.path.join(class_dir, "*"))):
        ext = os.path.splitext(path)[1].lower()
        if ext not in EXTS:
            continue
        if "_aug" in os.path.basename(path):
            continue  # don't re-augment an augmented file
        img = cv2.imread(path)
        if img is None:
            print(f"  !! could not read {path}")
            continue
        root, ext = os.path.splitext(path)
        for suffix, params in VARIANTS:
            out = rotate_3d(img, fov_deg=FOV, bg_color=BG, **params)
            out_path = f"{root}_aug_{suffix}{ext}"
            cv2.imwrite(out_path, out)
            count += 1
    print(f"  {os.path.basename(class_dir)} done")

print(f"\nDone. Wrote {count} augmented images.")
