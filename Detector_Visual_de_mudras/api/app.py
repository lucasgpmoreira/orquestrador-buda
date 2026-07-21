"""
FastAPI service for mudra classification using the landmark+CNN fusion.

Endpoints:
  GET  /health           -> liveness + loaded class list
  POST /predict          -> multipart file upload  (field name: "file")
  POST /predict/base64   -> JSON {"image": "<base64 jpeg/png>"}

Both predict endpoints return:
  {
    "detected": true,
    "n_hands": 2,
    "label": "Dhyana",
    "probability": 0.97,
    "topk": [{"label": "...", "probability": ...}, ...],
    "hands": [[[x, y], ... 21 pontos], ...],   # normalizados 0-1, por mao
    "fusion_weight_landmarks": 0.5
  }
If no hand is found: {"detected": false, "n_hands": 0, "label": null, ...}

Run locally:  uvicorn app:app --host 0.0.0.0 --port 8000
"""

import base64
import binascii
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from predictor import MudraFusionPredictor

app = FastAPI(title="Mudra Fusion API", version="1.0")
predictor: MudraFusionPredictor | None = None


@app.on_event("startup")
def _load():
    global predictor
    predictor = MudraFusionPredictor()


def _decode(buf: bytes):
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400,
                            detail="Could not decode image (expected jpeg/png bytes).")
    return img


@app.get("/health")
def health():
    if predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", "classes": predictor.classes,
            "device": predictor.device, "backbone": predictor.backbone,
            "fusion_weight_landmarks": predictor.w_lm}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    return JSONResponse(predictor.predict(_decode(data)))


class Base64Image(BaseModel):
    image: str   # base64-encoded jpeg/png (optionally a data URL)


@app.post("/predict/base64")
def predict_base64(payload: Base64Image):
    if predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    raw = payload.image
    if "," in raw and raw.strip().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        buf = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="invalid base64 image")
    return JSONResponse(predictor.predict(_decode(buf)))
