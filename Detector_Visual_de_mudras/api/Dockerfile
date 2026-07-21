# Mudra fusion classifier — REST API image.
# Build from the REPO ROOT (so the model files are in the build context):
#   docker build -f api/Dockerfile -t mudra-fusion-api .
#   docker run --rm -p 8000:8000 mudra-fusion-api
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    MUDRA_ROOT=/app

WORKDIR /app

# CPU-only PyTorch first (big layer, kept cached across later changes).
RUN pip install --no-cache-dir \
        torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu

# System libs needed by mediapipe / OpenCV at runtime (GL + GLES + EGL).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgles2 libegl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir -r /app/api/requirements.txt

# Copy source + model artifacts (train data / crops / logs excluded via .dockerignore).
COPY hand_landmarker.task /app/hand_landmarker.task
COPY landmarks/features_v2.py landmarks/mudra_v2.joblib /app/landmarks/
COPY cnn/make_crops.py cnn/mudra_cnn.pt /app/cnn/
COPY ensemble/fusion_weight.npy /app/ensemble/fusion_weight.npy
COPY api/ /app/api/

WORKDIR /app/api
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
