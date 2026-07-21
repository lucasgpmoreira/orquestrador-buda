"""
Run the trained CNN mudra classifier on an image or live webcam.

It detects the hand(s) with MediaPipe, crops exactly like make_crops.py (so the
input distribution matches training), then classifies the crop.

Usage:
    python predict_cnn.py --image path/to/photo.jpg
    python predict_cnn.py                         # webcam
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2
import torch
import timm
import torchvision.transforms as T
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from make_crops import crop_from_landmarks

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_TASK = os.path.join(ROOT, "hand_landmarker.task")
MODEL_CNN = os.path.join(HERE, "mudra_cnn.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TF = T.Compose([
    T.Resize((224, 224)), T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def load_model():
    ckpt = torch.load(MODEL_CNN, map_location=DEVICE)
    model = timm.create_model(ckpt["backbone"], pretrained=False,
                              num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    return model, ckpt["classes"]


@torch.no_grad()
def classify(model, classes, crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = TF(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
    prob = torch.softmax(model(x), 1)[0].cpu().numpy()
    idx = int(prob.argmax())
    return classes[idx], float(prob[idx])


def make_detector(video=False):
    mode = mp_vision.RunningMode.VIDEO if video else mp_vision.RunningMode.IMAGE
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_TASK),
        running_mode=mode, num_hands=2, min_hand_detection_confidence=0.3)
    return mp_vision.HandLandmarker.create_from_options(options)


def run_image(path):
    model, classes = load_model()
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with make_detector() as det:
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    crop = crop_from_landmarks(img, res.hand_landmarks)
    if crop is None:
        print("No hand detected.")
        return
    label, prob = classify(model, classes, crop)
    print(f"Prediction: {label}  ({prob*100:.1f}%)")


def run_webcam(camera=0):
    model, classes = load_model()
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
            crop = crop_from_landmarks(frame, res.hand_landmarks)
            txt = "Show a hand..."
            if crop is not None:
                label, prob = classify(model, classes, crop)
                txt = f"{label}  {prob*100:.0f}%"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 48), (0, 0, 0), -1)
            cv2.putText(frame, txt, (12, 33), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 200, 0), 2, cv2.LINE_AA)
            cv2.imshow("Mudra CNN - live (q to quit)", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    if args.image:
        run_image(args.image)
    else:
        run_webcam(args.camera)
