"""
Runtime ensemble predictor: combines the landmark classifier and the CNN.

It detects the hand(s) ONCE with MediaPipe, then:
  - builds the geometric feature vector  -> landmark model  -> probabilities
  - crops the hand the same way as training -> CNN          -> probabilities
  - blends them with the weight chosen by fusion_cv.py (fusion_weight.npy).

Usage:
    python predict_fusion.py --image path/to/photo.jpg
    python predict_fusion.py                  # webcam
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2
import torch
import timm
import joblib
import torchvision.transforms as T
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "cnn"))
sys.path.insert(0, os.path.join(ROOT, "landmarks"))

from features_v2 import build as build_lm_feat          # landmarks/
from make_crops import crop_from_landmarks               # cnn/
from predict_v2 import collect                           # landmarks/ (hand -> arrays)

MODEL_TASK = os.path.join(ROOT, "hand_landmarker.task")
LM_CLF = os.path.join(ROOT, "landmarks", "mudra_v2.joblib")
CNN_PT = os.path.join(ROOT, "cnn", "mudra_cnn.pt")
W_PATH = os.path.join(HERE, "fusion_weight.npy")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def load_models():
    bundle = joblib.load(LM_CLF)
    lm_model, classes = bundle["model"], bundle["classes"]
    ckpt = torch.load(CNN_PT, map_location=DEVICE)
    cnn = timm.create_model(ckpt["backbone"], pretrained=False,
                            num_classes=len(ckpt["classes"]))
    cnn.load_state_dict(ckpt["state_dict"])
    cnn.to(DEVICE).eval()
    assert classes == ckpt["classes"], "class order mismatch between models"
    w = float(np.load(W_PATH)[0]) if os.path.exists(W_PATH) else 0.5
    return lm_model, cnn, classes, w


@torch.no_grad()
def predict(lm_model, cnn, classes, w, img, res):
    coords, present, centers, n = collect(res)
    if n == 0:
        return None, None, 0
    p_lm = lm_model.predict_proba(
        build_lm_feat(coords, present, centers).reshape(1, -1))[0]
    crop = crop_from_landmarks(img, res.hand_landmarks)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    x = TF(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
    p_cnn = torch.softmax(cnn(x), 1)[0].cpu().numpy()
    p = w * p_lm + (1 - w) * p_cnn
    idx = int(p.argmax())
    return classes[idx], float(p[idx]), n


def make_detector(video=False):
    mode = mp_vision.RunningMode.VIDEO if video else mp_vision.RunningMode.IMAGE
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_TASK),
        running_mode=mode, num_hands=2, min_hand_detection_confidence=0.3)
    return mp_vision.HandLandmarker.create_from_options(options)


def run_image(path):
    lm_model, cnn, classes, w = load_models()
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with make_detector() as det:
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    label, prob, n = predict(lm_model, cnn, classes, w, img, res)
    if n == 0:
        print("No hand detected.")
    else:
        print(f"Prediction: {label}  ({prob*100:.1f}%)  [{n} hand(s), w_lm={w:.2f}]")


def run_webcam(camera=0):
    lm_model, cnn, classes, w = load_models()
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
            label, prob, n = predict(lm_model, cnn, classes, w, frame, res)
            txt = "Show a hand..." if n == 0 else f"{label}  {prob*100:.0f}%"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 48), (0, 0, 0), -1)
            cv2.putText(frame, txt, (12, 33), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 220, 0), 2, cv2.LINE_AA)
            cv2.imshow("Mudra FUSION - live (q to quit)", frame)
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
