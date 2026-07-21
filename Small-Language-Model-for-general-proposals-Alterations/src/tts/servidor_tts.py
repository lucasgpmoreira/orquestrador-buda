# =============================================================================
# tts/servidor_tts.py — Microsserviço de Text-to-Speech (Kokoro)
# =============================================================================
# Casca FastAPI fina sobre o núcleo Sintetizador. Carrega o pipeline Kokoro uma
# única vez na inicialização e o reutiliza em todas as requisições.
#
# Uso dentro do container (via docker-compose):
#   docker compose up tts
#
# Endpoints:
#   GET  /saude  — Verifica se o serviço está pronto
#   POST /falar  — Recebe texto (JSON) e devolve um arquivo WAV (binário)
#   GET  /docs   — Documentação interativa (Swagger UI)
#
# Exemplo:
#   curl -X POST http://localhost:9002/falar \
#     -H "Content-Type: application/json" \
#     -d '{"texto": "Hello, world.", "voz": "af_heart"}' \
#     --output fala.wav
# =============================================================================

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

# Permite importações no estilo "src.tts.sintetizador" dentro do container.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

from src.tts.sintetizador import LANG_CODE_PADRAO, VOZ_PADRAO, Sintetizador

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# Estado global: o sintetizador carregado.
estado = {"sintetizador": None}


# =============================================================================
# Modelos Pydantic
# =============================================================================

class FalarRequisicao(BaseModel):
    texto: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Texto a ser convertido em fala.",
        examples=["The Eightfold Path is the way to end suffering."],
    )
    voz: Optional[str] = Field(
        default=None,
        description="Voz do Kokoro (ex.: 'af_heart', 'am_michael'). Vazio = voz padrão.",
    )
    velocidade: float = Field(
        default=1.0, ge=0.5, le=2.0, description="Fator de velocidade da fala (1.0 = normal)."
    )

    @field_validator("texto")
    @classmethod
    def texto_nao_vazio(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("O texto não pode ser composto apenas de espaços em branco.")
        return v.strip()


class RespostaSaude(BaseModel):
    status: str
    lang_code: str
    voz_padrao: str


# =============================================================================
# Ciclo de vida
# =============================================================================

@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    lang_code = os.environ.get("LANG_CODE", LANG_CODE_PADRAO)
    voz_padrao = os.environ.get("VOZ_PADRAO", VOZ_PADRAO)

    logger.info("Inicializando serviço TTS (Kokoro)...")
    estado["sintetizador"] = Sintetizador(lang_code=lang_code, voz_padrao=voz_padrao)
    logger.info("Serviço TTS pronto.")

    yield

    logger.info("Encerrando serviço TTS...")
    estado["sintetizador"] = None


app = FastAPI(
    title="Serviço TTS — Text-to-Speech (Kokoro)",
    description="Converte texto em áudio WAV usando o Kokoro.",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/saude", response_model=RespostaSaude, tags=["Sistema"])
async def verificar_saude():
    """Confirma que o pipeline de síntese está carregado."""
    sintetizador = estado["sintetizador"]
    if sintetizador is None:
        raise HTTPException(status_code=503, detail="Sintetizador não carregado.")
    return RespostaSaude(
        status="ok",
        lang_code=sintetizador.lang_code,
        voz_padrao=sintetizador.voz_padrao,
    )


@app.post(
    "/falar",
    tags=["TTS"],
    summary="Converte texto em áudio WAV",
    responses={200: {"content": {"audio/wav": {}}, "description": "Áudio WAV gerado."}},
)
async def falar(requisicao: FalarRequisicao):
    """
    Recebe um texto e devolve um arquivo WAV (16-bit PCM, 24 kHz, mono).

    A resposta é o áudio binário com `Content-Type: audio/wav`. Use `--output`
    no curl para salvar em arquivo.
    """
    sintetizador = estado["sintetizador"]
    if sintetizador is None:
        raise HTTPException(status_code=503, detail="Serviço de síntese indisponível.")

    try:
        inicio = time.time()
        wav_bytes = sintetizador.sintetizar(
            texto=requisicao.texto,
            voz=requisicao.voz,
            velocidade=requisicao.velocidade,
        )
        tempo = round(time.time() - inicio, 2)
        logger.info(f"/falar ok em {tempo}s | '{requisicao.texto[:60]}'")

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": 'inline; filename="fala.wav"',
                "X-Tempo-Processamento": str(tempo),
            },
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Erro na síntese: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na síntese de voz: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    porta = int(os.environ.get("PORTA", 9002))
    logger.info(f"Iniciando serviço TTS na porta {porta}...")
    uvicorn.run("src.tts.servidor_tts:app", host="0.0.0.0", port=porta, log_level="info")
