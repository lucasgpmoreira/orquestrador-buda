# Detecção de Mudras 2026

Classificação de **mudras** (gestos de mão budistas) a partir de fotos, com
**10 classes**: Abhaya, Dharmachakra, Dhyana, Hakini, Karana, Namaskar,
Uttarabodhi, Vajra, Vajrapradama, Vitarka.

O dataset original tem ~12–13 fotos por classe (122 no total), expandido para
~1211 amostras úteis via augmentation: rotações de perspectiva 3D
(`augment_all.py`) + espelhamento horizontal (`mirror_augment.py`).

**Melhor resultado: fusão Landmarks + CNN = 0.963** de acurácia (validação
cruzada honesta). Veja a progressão completa em [docs/RESULTS.md](docs/RESULTS.md).

## Três abordagens

| Pasta | Abordagem | Ideia |
|-------|-----------|-------|
| [`landmarks/`](landmarks/) | **A — Landmarks + classificador** | MediaPipe extrai 21 pontos por mão; features geométricas alimentam um MLP. Rápido e leve. |
| [`cnn/`](cnn/) | **B — CNN nos recortes da mão** | A mão é recortada com o MediaPipe e classificada por uma CNN pré-treinada (transfer learning). Vê a oclusão dos dedos. |
| [`ensemble/`](ensemble/) | **C — Fusão A+B** | As duas abordagens são complementares; fundir as probabilidades dá o melhor resultado. |
| [`api/`](api/) | **API REST (Docker)** | Serviço FastAPI que recebe um frame e retorna a classificação pela fusão. |

Veja **[docs/RESULTS.md](docs/RESULTS.md)** para a comparação completa (acurácia,
matrizes de confusão, análise por classe).

## Estrutura

```
DeteccaoMudras2026/
├── hand_landmarker.task     # modelo MediaPipe (compartilhado)
├── train/<classe>/*.jpg     # dataset (originais + _aug_*)
├── landmarks/               # Abordagem A
├── cnn/                     # Abordagem B
├── ensemble/                # Abordagem C
├── api/                     # serviço REST + Dockerfile
└── docs/                    # resultados e imagens de exemplo
```

Dados e modelo MediaPipe ficam na **raiz** e são compartilhados pelas três
abordagens; cada pasta resolve esses caminhos via `ROOT = dirname(HERE)`.

## Dataset

O dataset de treinamento (`train/`, ~6.5 GB de fotos em alta resolução) **não é
versionado** no Git por causa do tamanho. Ele está **compartilhado no Google
Drive com o e-mail do núcleo NEURON (UFLA)**:

> https://drive.google.com/drive/u/7/folders/0AOEFGtqgiEB1Uk9PVA

É possível **requisitar acesso** pelo próprio Drive (ou com a equipe do núcleo).
Depois de baixar, coloque as pastas das classes em `train/<classe>/` na raiz do
repositório. A fonte original das 122 fotos é o Roboflow (ver
[README.roboflow.txt](README.roboflow.txt)); a augmentation é regenerada com
`landmarks/augment_all.py` + `landmarks/mirror_augment.py`.

## Como rodar

Instale as dependências (de preferência num venv; use o wheel de PyTorch que
casa com sua máquina — ver https://pytorch.org):

```bash
pip install -r requirements.txt
```

### A — Landmarks
```bash
cd landmarks
# (augmentation já aplicada ao dataset; rode só se regerar do zero:)
# python augment_all.py       # rotações 3D de perspectiva
# python mirror_augment.py    # espelhamento horizontal (mão/posição)
python cache_landmarks.py     # detecta mãos e cacheia landmarks brutos -> landmarks_raw.npz
python train_v2.py            # treina e avalia (CV agrupada, sem vazamento) -> mudra_v2.joblib
python predict_v2.py --image ../docs/example_preview.jpg
python predict_v2.py          # webcam
```
`train_mlp.py` / `extract_landmarks.py` / `predict.py` são a versão *baseline*
original (features mais simples), mantidos para comparação.

### B — CNN
```bash
cd cnn
python make_crops.py          # recorta a mão de cada foto -> cnn/crops/
python train_cnn.py           # CV agrupada + modelo final -> mudra_cnn.pt
python predict_cnn.py --image ../docs/example_preview.jpg
```

### C — Fusão (recomendado)
```bash
cd ensemble
python fusion_cv.py           # avalia A, B e a fusão lado a lado; salva fusion_weight.npy
python predict_fusion.py --image ../docs/example_preview.jpg
python predict_fusion.py      # webcam
```

## API REST — receber um frame e classificar

A pasta [`api/`](api/) expõe a **fusão** como um serviço HTTP: você envia uma
imagem (um frame) e recebe a classificação em JSON. Os modelos são carregados
uma única vez na inicialização.

### 1. Subir o serviço

**Com Docker (recomendado)** — construa da **raiz** do repositório (o build
precisa dos modelos no contexto):
```bash
docker build -f api/Dockerfile -t mudra-fusion-api .
docker run --rm -p 8000:8000 mudra-fusion-api
# ou, mais simples:
docker compose up --build
```

**Sem Docker (dev):**
```bash
pip install -r api/requirements.txt        # + torch/torchvision (CPU ou GPU)
cd api && uvicorn app:app --host 0.0.0.0 --port 8000
```

O serviço sobe em `http://localhost:8000`. A imagem Docker usa **PyTorch CPU**
(portátil, sem GPU); cada frame leva ~0,5 s.

### 2. Endpoints

| Método | Rota | Entrada |
|--------|------|---------|
| `GET`  | `/health` | — (status, classes, device) |
| `POST` | `/predict` | upload `multipart/form-data`, campo **`file`** (jpeg/png) |
| `POST` | `/predict/base64` | JSON `{"image": "<base64>"}` (ideal para frames de webcam) |
| `GET`  | `/docs` | Swagger UI interativo |

### 3. Chamar

```bash
# upload de uma imagem
curl -X POST http://localhost:8000/predict -F "file=@foto.jpg"

# checar se está no ar
curl http://localhost:8000/health
```

Resposta:
```json
{
  "detected": true,
  "n_hands": 2,
  "label": "Abhaya",
  "probability": 0.94,
  "topk": [
    {"label": "Abhaya", "probability": 0.94},
    {"label": "Dhyana", "probability": 0.01},
    {"label": "Vajra",  "probability": 0.01}
  ],
  "fusion_weight_landmarks": 0.5
}
```
Se nenhuma mão for detectada: `{"detected": false, "n_hands": 0, "label": null, ...}`

### 4. Enviar frames da webcam (Python)

```python
import cv2, requests
ok, buf = cv2.imencode(".jpg", frame)              # frame = ndarray BGR (OpenCV)
r = requests.post("http://localhost:8000/predict",
                  files={"file": ("f.jpg", buf.tobytes(), "image/jpeg")})
print(r.json()["label"])
```
Há um cliente pronto que captura a webcam e mostra a predição em tempo real:
```bash
python api/client_example.py --url http://localhost:8000
```

Referência completa (variáveis de ambiente, etc.) em [api/README.md](api/README.md).

## Avaliação honesta

Toda avaliação usa **StratifiedGroupKFold** agrupando pelo id da foto original,
de modo que variantes aumentadas (`_aug_*`) da mesma foto nunca caem em folds
diferentes. Sem isso, a acurácia seria inflada pelo augmentation. Os números das
três abordagens são, por isso, diretamente comparáveis.
