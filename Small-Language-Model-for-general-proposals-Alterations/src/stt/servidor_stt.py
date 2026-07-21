# =============================================================================
# stt/servidor_stt.py — Microsserviço de Speech-to-Text (Whisper)
# =============================================================================
# Casca FastAPI fina sobre o núcleo Transcritor. Carrega o modelo Whisper uma
# única vez na inicialização e o reutiliza em todas as requisições.
#
# Uso dentro do container (via docker-compose):
#   docker compose up stt
#
# Endpoints:
#   GET  /saude        — Verifica se o serviço está pronto
#   POST /transcrever  — Recebe um arquivo de áudio e devolve o texto
#   GET  /docs         — Documentação interativa (Swagger UI)
#
# Exemplo:
#   curl -X POST http://localhost:9001/transcrever \
#     -F "audio=@minha_fala.wav" -F "idioma=en"
# =============================================================================

import logging
import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

# Permite importações no estilo "src.stt.transcritor" dentro do container.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.stt.transcritor import MODELO_WHISPER_PADRAO, Transcritor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# Estado global: o transcritor carregado.
estado = {"transcritor": None}

# Contexto de vocabulário passado ao Whisper (initial_prompt). O visitante fala
# de budismo e dos 10 mudras; listar esses termos raros faz o modelo reconhecê-los
# em vez de aproximá-los por som (ex.: "nirvana" -> "a vana"). Sobrescreva com a
# env STT_INITIAL_PROMPT se mudar o domínio.
PROMPT_DOMINIO_PADRAO = (
    "A visitor speaks to a Buddha statue in an art exhibition about Buddhism. "
    "Likely words: nirvana, dharma, karma, mudra, meditation, mindfulness, "
    "compassion, enlightenment, suffering, impermanence, the Buddha. "
    "Mudra names: Abhaya, Dharmachakra, Dhyana, Hakini, Karana, Namaskar, "
    "Uttarabodhi, Vajra, Vajrapradama, Vitarka."
)


# =============================================================================
# Modelos Pydantic
# =============================================================================

class Segmento(BaseModel):
    inicio: float = Field(description="Tempo de início do trecho, em segundos.")
    fim: float = Field(description="Tempo de fim do trecho, em segundos.")
    texto: str = Field(description="Texto transcrito do trecho.")


class TranscricaoResposta(BaseModel):
    texto: str = Field(description="Transcrição completa do áudio.")
    idioma: str = Field(description="Idioma detectado ou informado.")
    duracao_segundos: float = Field(description="Duração do áudio em segundos.")
    tempo_processamento: float = Field(description="Tempo de transcrição em segundos.")
    segmentos: list[Segmento] = Field(description="Trechos com marcação de tempo.")


class RespostaSaude(BaseModel):
    status: str
    modelo: str
    dispositivo: str


# =============================================================================
# Ciclo de vida
# =============================================================================

@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    modelo = os.environ.get("MODELO_WHISPER", MODELO_WHISPER_PADRAO)
    dispositivo = os.environ.get("DISPOSITIVO", "cpu")
    compute_type = os.environ.get("COMPUTE_TYPE", "int8" if dispositivo == "cpu" else "float16")
    initial_prompt = os.environ.get("STT_INITIAL_PROMPT", PROMPT_DOMINIO_PADRAO)

    logger.info(f"Inicializando serviço STT (Whisper '{modelo}')...")
    estado["transcritor"] = Transcritor(
        modelo=modelo,
        dispositivo=dispositivo,
        compute_type=compute_type,
        initial_prompt=initial_prompt,
    )
    logger.info("Serviço STT pronto.")

    yield

    logger.info("Encerrando serviço STT...")
    estado["transcritor"] = None


app = FastAPI(
    title="Serviço STT — Speech-to-Text (Whisper)",
    description="Transcreve áudio em texto usando o Whisper (faster-whisper).",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/saude", response_model=RespostaSaude, tags=["Sistema"])
async def verificar_saude():
    """Confirma que o modelo de transcrição está carregado."""
    transcritor = estado["transcritor"]
    if transcritor is None:
        raise HTTPException(status_code=503, detail="Modelo de transcrição não carregado.")
    return RespostaSaude(
        status="ok",
        modelo=transcritor.nome_modelo,
        dispositivo=transcritor.dispositivo,
    )


@app.post("/transcrever", response_model=TranscricaoResposta, tags=["STT"])
async def transcrever(
    audio: UploadFile = File(..., description="Arquivo de áudio (wav, mp3, m4a, ogg...)."),
    idioma: Optional[str] = Form(
        default=None,
        description="Código do idioma (ex.: 'en', 'pt'). Vazio = detecção automática.",
    ),
):
    """
    Recebe um arquivo de áudio e devolve a transcrição em texto.

    O áudio pode estar em qualquer formato suportado pelo PyAV (wav, mp3, m4a,
    ogg, flac). Se `idioma` não for informado, o Whisper detecta automaticamente.
    """
    transcritor = estado["transcritor"]
    if transcritor is None:
        raise HTTPException(status_code=503, detail="Serviço de transcrição indisponível.")

    conteudo = await audio.read()
    if not conteudo:
        raise HTTPException(status_code=400, detail="Arquivo de áudio vazio.")

    # Persiste o áudio em um arquivo temporário para o decodificador (PyAV) ler.
    sufixo = Path(audio.filename or "audio").suffix or ".bin"
    caminho_temp = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=sufixo) as f:
            f.write(conteudo)
            caminho_temp = f.name

        idioma_norm = (idioma or "").strip().lower() or None

        inicio = time.time()
        resultado = transcritor.transcrever(caminho_temp, idioma=idioma_norm)
        tempo = round(time.time() - inicio, 2)

        logger.info(f"/transcrever ok em {tempo}s | '{resultado['texto'][:60]}'")

        return TranscricaoResposta(
            texto=resultado["texto"],
            idioma=resultado["idioma"],
            duracao_segundos=resultado["duracao_segundos"],
            tempo_processamento=tempo,
            segmentos=[Segmento(**s) for s in resultado["segmentos"]],
        )

    except Exception as e:
        logger.error(f"Erro na transcrição: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na transcrição: {str(e)}")
    finally:
        if caminho_temp and Path(caminho_temp).exists():
            os.unlink(caminho_temp)


if __name__ == "__main__":
    import uvicorn

    porta = int(os.environ.get("PORTA", 9001))
    logger.info(f"Iniciando serviço STT na porta {porta}...")
    uvicorn.run("src.stt.servidor_stt:app", host="0.0.0.0", port=porta, log_level="info")
