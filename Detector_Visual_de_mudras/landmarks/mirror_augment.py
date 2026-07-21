"""
Add horizontally-MIRRORED variants of the dataset, so the model generalizes
across handedness (left vs right hand) and left/right position in the frame,
instead of memorizing the fixed pose/region of the original photos.

For every ORIGINAL image (those without an _aug_ suffix) we write 5 mirrored
variants alongside it:
    _aug_mir       horizontal flip
    _aug_miry35    flip + yaw  +35 deg
    _aug_mirym35   flip + yaw  -35 deg
    _aug_mirp30    flip + pitch +30 deg
    _aug_mirpm30   flip + pitch -30 deg

Combined with the existing augment_all output (orig + 4 rotations) this gives
10 balanced variants per original (5 normal orientation + 5 mirrored). The
_aug_mir* tokens are alphanumeric, so the leak-free grouping in
cache_landmarks / train_cnn / fusion_cv still maps every variant back to its
original photo.

Run AFTER augment_all.py (or on a fresh dataset):  python mirror_augment.py
"""

import os
import glob
import cv2
from perspective3d import rotate_3d

TRAIN_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "train")
EXTS = (".jpg", ".jpeg", ".png", ".bmp")
BG = (0, 0, 0)
FOV = 50.0

# (suffix, rotation params) applied to the FLIPPED image. "" = flip only.
VARIANTS = [
    ("mir",    dict(yaw_deg=0.0,   pitch_deg=0.0)),
    ("miry35", dict(yaw_deg=35.0,  pitch_deg=0.0)),
    ("mirym35", dict(yaw_deg=-35.0, pitch_deg=0.0)),
    ("mirp30", dict(yaw_deg=0.0,   pitch_deg=30.0)),
    ("mirpm30", dict(yaw_deg=0.0,   pitch_deg=-30.0)),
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
            continue  # only mirror originals, never an augmented file
        img = cv2.imread(path)
        if img is None:
            print(f"  !! could not read {path}")
            continue
        flipped = cv2.flip(img, 1)              # horizontal mirror
        root, ext = os.path.splitext(path)
        for suffix, params in VARIANTS:
            out_path = f"{root}_aug_{suffix}{ext}"
            if os.path.exists(out_path):
                continue
            if params["yaw_deg"] == 0.0 and params["pitch_deg"] == 0.0:
                out = flipped
            else:
                out = rotate_3d(flipped, fov_deg=FOV, bg_color=BG, **params)
            cv2.imwrite(out_path, out)
            count += 1
    print(f"  {os.path.basename(class_dir)} done")

print(f"\nDone. Wrote {count} mirrored images.")
