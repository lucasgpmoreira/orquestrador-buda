# Mudra Fusion API

Serviço REST que recebe um **frame** (imagem) e devolve a classificação do mudra
usando a **fusão landmarks + CNN** (a abordagem de melhor acurácia, 0.963).
Os dois modelos são carregados uma única vez na inicialização.

## Endpoints

| Método | Rota | Entrada | Saída |
|--------|------|---------|-------|
| `GET`  | `/health` | — | status, lista de classes, device, peso da fusão |
| `POST` | `/predict` | `multipart/form-data`, campo `file` (jpeg/png) | JSON de predição |
| `POST` | `/predict/base64` | JSON `{"image": "<base64>"}` (aceita data URL) | JSON de predição |

Documentação interativa automática em `/docs` (Swagger UI).

### Formato da resposta
```json
{
  "detected": true,
  "n_hands": 2,
  "label": "Dhyana",
  "probability": 0.97,
  "topk": [
    {"label": "Dhyana", "probability": 0.97},
    {"label": "Uttarabodhi", "probability": 0.02},
    {"label": "Vajrapradama", "probability": 0.005}
  ],
  "fusion_weight_landmarks": 0.5
}
```
Sem mão detectada: `{"detected": false, "n_hands": 0, "label": null, "probability": null, "topk": []}`

## Rodar com Docker (recomendado)

Construa a partir da **raiz do repositório** (o build precisa dos arquivos de
modelo no contexto):

```bash
docker build -f api/Dockerfile -t mudra-fusion-api .
docker run --rm -p 8000:8000 mudra-fusion-api
```

Ou com docker-compose (também da raiz):
```bash
docker compose up --build
```

A imagem usa **PyTorch CPU** — portátil, sem precisar de GPU/nvidia-docker.
MediaPipe roda em CPU; a inferência de um frame leva ~100–200 ms.

## Rodar sem Docker (dev)

```bash
pip install -r api/requirements.txt        # + torch/torchvision CPU ou GPU
cd api
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Exemplos de uso

```bash
# upload de arquivo
curl -X POST http://localhost:8000/predict -F "file=@foto.jpg"

# health
curl http://localhost:8000/health
```

Python (enviando um frame da webcam):
```bash
pip install opencv-python requests
python api/client_example.py --url http://localhost:8000
```

```python
import cv2, requests
ok, buf = cv2.imencode(".jpg", frame)              # frame = ndarray BGR (OpenCV)
r = requests.post("http://localhost:8000/predict",
                  files={"file": ("f.jpg", buf.tobytes(), "image/jpeg")})
print(r.json()["label"])
```

## Configuração (variáveis de ambiente)

Os caminhos dos modelos são resolvidos a partir da raiz do repo, mas podem ser
sobrescritos:

| Variável | Default |
|----------|---------|
| `MUDRA_ROOT` | raiz do repositório (pai de `api/`) |
| `MUDRA_HAND_TASK` | `hand_landmarker.task` |
| `MUDRA_LM_MODEL` | `landmarks/mudra_v2.joblib` |
| `MUDRA_CNN_MODEL` | `cnn/mudra_cnn.pt` |
| `MUDRA_FUSION_WEIGHT` | `ensemble/fusion_weight.npy` |
