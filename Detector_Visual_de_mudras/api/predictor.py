"""
MudraFusionPredictor — loads both models once and classifies a single frame
with the late-fusion ensemble (landmarks + CNN), the same recipe as
ensemble/predict_fusion.py but packaged for serving.

Designed to be imported by the API: construct once at startup, then call
.predict(bgr_frame) per request. A lock serializes access to the MediaPipe
detector, which is not guaranteed thread-safe.
"""

import os
import threading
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

# Make the two approach packages importable (features_v2, crop_from_landmarks).
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MUDRA_ROOT", os.path.dirname(HERE))
import sys
sys.path.insert(0, os.path.join(ROOT, "landmarks"))
sys.path.insert(0, os.path.join(ROOT, "cnn"))

from features_v2 import build as build_lm_feat        # landmarks/features_v2.py
from make_crops import crop_from_landmarks            # cnn/make_crops.py

MODEL_TASK = os.environ.get("MUDRA_HAND_TASK", os.path.join(ROOT, "hand_landmarker.task"))
LM_CLF = os.environ.get("MUDRA_LM_MODEL", os.path.join(ROOT, "landmarks", "mudra_v2.joblib"))
CNN_PT = os.environ.get("MUDRA_CNN_MODEL", os.path.join(ROOT, "cnn", "mudra_cnn.pt"))
W_PATH = os.environ.get("MUDRA_FUSION_WEIGHT", os.path.join(ROOT, "ensemble", "fusion_weight.npy"))

_TF = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                 T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def _collect(res):
    """HandLandmarker result -> (coords(2,21,3), present(2), centers(2,2), n)."""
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


class MudraFusionPredictor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        bundle = joblib.load(LM_CLF)
        self.lm_model = bundle["model"]
        self.classes = list(bundle["classes"])

        ckpt = torch.load(CNN_PT, map_location=self.device, weights_only=False)
        if list(ckpt["classes"]) != self.classes:
            raise RuntimeError("class order mismatch between landmark and CNN models")
        self.cnn = timm.create_model(ckpt["backbone"], pretrained=False,
                                     num_classes=len(self.classes))
        self.cnn.load_state_dict(ckpt["state_dict"])
        self.cnn.to(self.device).eval()
        self.backbone = ckpt["backbone"]

        self.w_lm = float(np.load(W_PATH)[0]) if os.path.exists(W_PATH) else 0.5

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_TASK),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2, min_hand_detection_confidence=0.3)
        self.detector = mp_vision.HandLandmarker.create_from_options(options)
        self._lock = threading.Lock()

    @torch.no_grad()
    def predict(self, bgr_frame, topk=3):
        """bgr_frame: HxWx3 uint8 (OpenCV BGR). Returns a result dict."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        with self._lock:
            res = self.detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            coords, present, centers, n = _collect(res)
            if n == 0:
                return {"detected": False, "n_hands": 0, "label": None,
                        "probability": None, "topk": [], "hands": []}
            hands = [[[round(float(p.x), 4), round(float(p.y), 4)] for p in hand]
                     for hand in res.hand_landmarks]
            p_lm = self.lm_model.predict_proba(
                build_lm_feat(coords, present, centers).reshape(1, -1))[0]
            crop = crop_from_landmarks(bgr_frame, res.hand_landmarks)
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            x = _TF(Image.fromarray(crop_rgb)).unsqueeze(0).to(self.device)
            p_cnn = torch.softmax(self.cnn(x), 1)[0].cpu().numpy()

        p = self.w_lm * p_lm + (1 - self.w_lm) * p_cnn
        order = np.argsort(p)[::-1]
        idx = int(order[0])
        top = [{"label": self.classes[i], "probability": round(float(p[i]), 4)}
               for i in order[:topk]]
        return {
            "detected": True,
            "n_hands": n,
            "label": self.classes[idx],
            "probability": round(float(p[idx]), 4),
            "topk": top,
            "hands": hands,
            "fusion_weight_landmarks": round(self.w_lm, 3),
        }
