"""
Run the trained mudra classifier on a single image or a live webcam.

Usage:
    python predict.py --image path/to/photo.jpg     # classify one image
    python predict.py --image photo.jpg --save out.jpg
    python predict.py                                # live webcam (default)
    python predict.py --camera 1                      # pick another camera

Press 'q' or ESC to quit the webcam window.

It reuses build_feature() from extract_landmarks.py, so the features fed to
the model are identical to those used during training.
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

from extract_landmarks import build_feature

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                     # repo root: shared MediaPipe model
MODEL_TASK = os.path.join(ROOT, "hand_landmarker.task")
MODEL_CLF = os.path.join(HERE, "mudra_mlp.joblib")

# 21-point hand skeleton connections (MediaPipe Hands topology).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm base
]


def load_classifier():
    bundle = joblib.load(MODEL_CLF)
    return bundle["model"], bundle["classes"]


def predict_vector(model, classes, feat):
    """Return (label, probability) for a 132-value feature vector."""
    proba = model.predict_proba(feat.reshape(1, -1))[0]
    idx = int(np.argmax(proba))
    return classes[idx], float(proba[idx])


def draw_hands(frame, hand_landmarks):
    h, w = frame.shape[:2]
    for hand in hand_landmarks:
        pts = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)


def put_label(frame, text, ok=True):
    color = (0, 180, 0) if ok else (60, 60, 200)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 48), (0, 0, 0), -1)
    cv2.putText(frame, text, (12, 33), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, color, 2, cv2.LINE_AA)


def run_image(path, save_path=None):
    model, classes = load_classifier()
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_TASK),
        running_mode=mp_vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=0.3,
    )
    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    feat, n = build_feature(res.hand_landmarks, res.handedness)
    if n == 0:
        print("No hand detected.")
        put_label(img, "No hand detected", ok=False)
    else:
        label, prob = predict_vector(model, classes, feat)
        print(f"Prediction: {label}  ({prob*100:.1f}%)  [{n} hand(s)]")
        draw_hands(img, res.hand_landmarks)
        put_label(img, f"{label}  {prob*100:.0f}%  ({n}h)")

    if save_path:
        cv2.imwrite(save_path, img)
        print(f"Saved annotated image -> {save_path}")
    else:
        show = cv2.resize(img, None, fx=900 / img.shape[1], fy=900 / img.shape[1]) \
            if img.shape[1] > 900 else img
        cv2.imshow("Mudra prediction", show)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_webcam(camera=0):
    model, classes = load_classifier()
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera}")

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_TASK),
        running_mode=mp_vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.3,
    )
    print("Webcam running. Press 'q' or ESC to quit.")
    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms = int((time.time() - t0) * 1000)
            res = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

            feat, n = build_feature(res.hand_landmarks, res.handedness)
            if n == 0:
                put_label(frame, "Show a hand...", ok=False)
            else:
                label, prob = predict_vector(model, classes, feat)
                draw_hands(frame, res.hand_landmarks)
                put_label(frame, f"{label}  {prob*100:.0f}%  ({n}h)")

            cv2.imshow("Mudra - live (q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Mudra gesture classifier")
    ap.add_argument("--image", help="classify a single image file")
    ap.add_argument("--save", help="save annotated image instead of showing it")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    args = ap.parse_args()

    if args.image:
        run_image(args.image, args.save)
    else:
        run_webcam(args.camera)
