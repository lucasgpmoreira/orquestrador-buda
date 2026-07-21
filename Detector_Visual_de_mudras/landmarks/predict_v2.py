"""
Run the improved landmark classifier (features_v2 + mudra_v2.joblib) on an
image or live webcam. Same UX as predict.py, but uses the richer geometric
features so it matches the 0.899 model.

Usage:
    python predict_v2.py --image path/to/photo.jpg [--save out.jpg]
    python predict_v2.py                 # webcam
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import joblib

from features_v2 import build
from predict import HAND_CONNECTIONS, draw_hands, put_label

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                     # repo root: shared MediaPipe model
MODEL_TASK = os.path.join(ROOT, "hand_landmarker.task")
MODEL_CLF = os.path.join(HERE, "mudra_v2.joblib")


def collect(res):
    """HandLandmarker result -> (coords(2,21,3), present(2), centers(2,2))."""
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
    return coords, present, centers, int(present.sum())


def load_clf():
    b = joblib.load(MODEL_CLF)
    return b["model"], b["classes"]


def predict(model, classes, coords, present, centers):
    feat = build(coords, present, centers).reshape(1, -1)
    proba = model.predict_proba(feat)[0]
    idx = int(np.argmax(proba))
    return classes[idx], float(proba[idx])


def make_detector(video=False):
    mode = mp_vision.RunningMode.VIDEO if video else mp_vision.RunningMode.IMAGE
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_TASK),
        running_mode=mode, num_hands=2, min_hand_detection_confidence=0.3)
    return mp_vision.HandLandmarker.create_from_options(options)


def run_image(path, save_path=None):
    model, classes = load_clf()
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with make_detector() as det:
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    coords, present, centers, n = collect(res)
    if n == 0:
        print("No hand detected.")
        put_label(img, "No hand detected", ok=False)
    else:
        label, prob = predict(model, classes, coords, present, centers)
        print(f"Prediction: {label}  ({prob*100:.1f}%)  [{n} hand(s)]")
        draw_hands(img, res.hand_landmarks)
        put_label(img, f"{label}  {prob*100:.0f}%  ({n}h)")
    if save_path:
        cv2.imwrite(save_path, img)
        print(f"Saved -> {save_path}")
    else:
        show = cv2.resize(img, None, fx=900 / img.shape[1], fy=900 / img.shape[1]) \
            if img.shape[1] > 900 else img
        cv2.imshow("Mudra v2", show)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_webcam(camera=0):
    model, classes = load_clf()
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera}")
    print("Webcam running. Press 'q' or ESC to quit.")
    with make_detector(video=True) as det:
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = int((time.time() - t0) * 1000)
            res = det.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            coords, present, centers, n = collect(res)
            if n == 0:
                put_label(frame, "Show a hand...", ok=False)
            else:
                label, prob = predict(model, classes, coords, present, centers)
                draw_hands(frame, res.hand_landmarks)
                put_label(frame, f"{label}  {prob*100:.0f}%  ({n}h)")
            cv2.imshow("Mudra v2 - live (q to quit)", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--save")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    if args.image:
        run_image(args.image, args.save)
    else:
        run_webcam(args.camera)
