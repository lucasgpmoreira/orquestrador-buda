# =============================================================================
# gateway/servidor_voz.py — Gateway de Voz (orquestra STT -> LLM/RAG -> TTS)
# =============================================================================
# Ponto de entrada único do pipeline de voz. Recebe um áudio, transcreve com o
# Whisper, responde com o servidor LLM (RAG por padrão) e devolve a resposta
# falada pelo Kokoro — tudo em uma única chamada.
#
# Uso dentro do container (via docker-compose):
#   docker compose up gateway        # sobe gateway + stt + tts + servidor
#
# Endpoints:
#   GET  /saude      — Saúde do gateway e dos serviços dependentes
#   POST /conversar  — áudio -> (transcrição + resposta + áudio falado em base64)
#   GET  /docs       — Documentação interativa (Swagger UI)
#
# Exemplo:
#   curl -X POST http://localhost:8080/conversar \
#     -F "audio=@pergunta.wav" -F "idioma=en" -F "modo=rag" | jq -r .audio_base64 \
#     | base64 -d > resposta.wav
# =============================================================================

import base64
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

# Permite importações no estilo "src.gateway.orquestrador" dentro do container.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.gateway.orquestrador import ErroServico, Orquestrador
from src.utils.prompts import ajustar_pronuncia

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# Estado global: o orquestrador (cliente HTTP) e configurações padrão.
estado = {
    "orquestrador": None,
    "modo_padrao": "rag",   # "rag" (factual) ou "gerar" (criativo)
    "top_k": 3,
    "voz": None,            # None = voz padrão do serviço TTS
}


# =============================================================================
# Modelos Pydantic (resposta)
# =============================================================================

class Tempos(BaseModel):
    stt: float = Field(description="Tempo da transcrição (s).")
    llm: float = Field(description="Tempo da resposta do modelo (s).")
    tts: float = Field(description="Tempo da síntese de voz (s).")
    total: float = Field(description="Tempo total do pipeline (s).")


class ConversarResposta(BaseModel):
    transcricao: str = Field(description="Texto reconhecido a partir do áudio de entrada.")
    idioma: str = Field(description="Idioma detectado/usado na transcrição.")
    resposta: str = Field(description="Resposta em texto produzida pelo modelo.")
    modo: str = Field(description="Caminho usado: 'rag' (factual) ou 'gerar' (criativo).")
    fonte: Optional[str] = Field(
        default=None,
        description="Cascata real do servidor no modo RAG: 'rag+ollama', 'rag_verbatim', "
        "'ollama_livre' ou 'template'. None no modo 'gerar'.",
    )
    score: Optional[float] = Field(default=None, description="Score de similaridade (apenas no modo RAG).")
    confiavel: Optional[bool] = Field(default=None, description="Se a resposta RAG passou do limiar.")
    audio_base64: str = Field(description="Áudio WAV da resposta, codificado em base64.")
    formato_audio: str = Field(default="wav", description="Formato do áudio em audio_base64.")
    tempos: Tempos = Field(description="Tempos de cada etapa do pipeline.")


class ConfigTTS(BaseModel):
    """Configuração da síntese de voz para o fluxo de interação do robô."""

    enabled: bool = Field(default=True, description="False = retorna só o texto, sem áudio.")
    voz: Optional[str] = Field(default=None, description="Voz do Kokoro (vazio = padrão).")
    velocidade: float = Field(default=1.0, ge=0.5, le=2.0)


class InteragirGatewayRequisicao(BaseModel):
    """Contexto de percepção do robô + configuração de TTS (fala proativa)."""

    trigger: str = Field(default="gaze", description="'gaze' ou 'mudra'.")
    attention_state: Optional[str] = None
    gaze_duration: float = Field(default=0.0, ge=0.0)
    emotion: Optional[Dict[str, Any]] = Field(default=None, description="{label, confidence}")
    mudra: Optional[Dict[str, Any]] = Field(default=None, description="{label, probability}")
    interaction_count: int = Field(default=0, ge=0)
    session_id: str = Field(default="exhibit")
    tts: ConfigTTS = Field(default_factory=ConfigTTS)


class InteragirGatewayResposta(BaseModel):
    texto: str = Field(description="Fala do robô em texto.")
    fonte: str = Field(description="'rag+ollama', 'rag_verbatim' ou 'template'.")
    pergunta_rag: str = Field(description="Query RAG usada.")
    score: Optional[float] = None
    tema: Optional[str] = None
    audio_base64: Optional[str] = Field(default=None, description="WAV em base64; null se TTS desativado/falhou.")
    formato_audio: str = "wav"
    tempos: dict[str, float] = Field(description="Tempos: llm, tts, total (s).")


class RespostaSaude(BaseModel):
    status: str
    servicos: dict[str, bool] = Field(description="Disponibilidade de cada serviço dependente.")


def _velocidade_por_emocao(contexto: Optional[Dict[str, Any]], velocidade: float) -> float:
    """Fala um pouco mais lenta/acolhedora para expressão aparente negativa."""
    emocao = (contexto or {}).get("emotion") or {}
    if emocao.get("label") == "negative_expression":
        return round(max(0.5, velocidade * 0.9), 2)
    return velocidade


# =============================================================================
# Ciclo de vida
# =============================================================================

@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    stt_url = os.environ.get("STT_URL", "http://stt:9001")
    llm_url = os.environ.get("SERVIDOR_URL", "http://servidor:8000")
    tts_url = os.environ.get("TTS_URL", "http://tts:9002")

    estado["modo_padrao"] = os.environ.get("MODO_PADRAO", "rag").strip().lower()
    estado["top_k"] = int(os.environ.get("TOP_K", "3"))
    estado["voz"] = os.environ.get("VOZ") or None

    logger.info(
        f"Inicializando gateway de voz | STT={stt_url} LLM={llm_url} TTS={tts_url} "
        f"modo_padrao={estado['modo_padrao']}"
    )
    estado["orquestrador"] = Orquestrador(stt_url=stt_url, llm_url=llm_url, tts_url=tts_url)
    logger.info("Gateway de voz pronto.")

    yield

    logger.info("Encerrando gateway de voz...")
    await estado["orquestrador"].fechar()
    estado["orquestrador"] = None


app = FastAPI(
    title="Gateway de Voz — STT -> LLM/RAG -> TTS",
    description=(
        "Pipeline de voz fim-a-fim: recebe áudio, transcreve com Whisper, "
        "responde com o modelo (RAG por padrão) e devolve a resposta falada com Kokoro."
    ),
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/saude", response_model=RespostaSaude, tags=["Sistema"])
async def verificar_saude():
    """Saúde do gateway e dos três serviços que ele orquestra."""
    orq = estado["orquestrador"]
    if orq is None:
        raise HTTPException(status_code=503, detail="Gateway não inicializado.")
    servicos = await orq.saude_dos_servicos()
    status = "ok" if all(servicos.values()) else "degradado"
    return RespostaSaude(status=status, servicos=servicos)


@app.post("/interagir", response_model=InteragirGatewayResposta, tags=["Robô"])
async def interagir(requisicao: InteragirGatewayRequisicao):
    """
    Fala proativa do robô do Buda (sem áudio de entrada): recebe o contexto de
    percepção (gatilho de atenção ou mudra, expressão aparente), obtém o texto
    do servidor LLM (/interagir) e o sintetiza com o Kokoro. Se o TTS falhar,
    devolve o texto com `audio_base64=null` — o robô decide o que fazer.
    """
    orq = estado["orquestrador"]
    if orq is None:
        raise HTTPException(status_code=503, detail="Gateway indisponível.")

    contexto = requisicao.model_dump(exclude={"tts"})
    inicio_total = time.time()

    try:
        t0 = time.time()
        resposta = await orq.interagir(contexto)
        t_llm = round(time.time() - t0, 2)
    except ErroServico as e:
        logger.error(f"Falha no serviço '{e.servico}': {e.detalhe}")
        raise HTTPException(status_code=502, detail=f"Falha no serviço '{e.servico}': {e.detalhe}")

    texto = resposta.get("texto", "").strip()
    if not texto:
        raise HTTPException(status_code=502, detail="O servidor LLM não retornou texto.")

    audio_base64 = None
    t_tts = 0.0
    if requisicao.tts.enabled:
        velocidade = _velocidade_por_emocao(contexto, requisicao.tts.velocidade)
        try:
            t0 = time.time()
            wav_bytes = await orq.sintetizar(
                texto=ajustar_pronuncia(texto),
                voz=requisicao.tts.voz or estado["voz"],
                velocidade=velocidade,
            )
            t_tts = round(time.time() - t0, 2)
            audio_base64 = base64.b64encode(wav_bytes).decode("ascii")
        except ErroServico as e:
            logger.warning(f"TTS falhou ({e.detalhe}); devolvendo apenas o texto.")

    total = round(time.time() - inicio_total, 2)
    logger.info(
        f"/interagir trigger={requisicao.trigger} fonte={resposta.get('fonte')} "
        f"llm={t_llm}s tts={t_tts}s total={total}s | '{texto[:50]}'"
    )

    return InteragirGatewayResposta(
        texto=texto,
        fonte=resposta.get("fonte", ""),
        pergunta_rag=resposta.get("pergunta_rag", ""),
        score=resposta.get("score"),
        tema=resposta.get("tema"),
        audio_base64=audio_base64,
        tempos={"llm": t_llm, "tts": t_tts, "total": total},
    )


@app.post("/conversar", response_model=ConversarResposta, tags=["Voz"])
async def conversar(
    audio: UploadFile = File(..., description="Áudio com a fala/pergunta do usuário."),
    idioma: Optional[str] = Form(default=None, description="Idioma do áudio (ex.: 'en', 'pt'). Vazio = automático."),
    modo: Optional[str] = Form(default=None, description="'rag' (factual, padrão) ou 'gerar' (criativo)."),
    voz: Optional[str] = Form(default=None, description="Voz do TTS (ex.: 'af_heart'). Vazio = padrão."),
    velocidade: float = Form(default=1.0, description="Velocidade da fala sintetizada (0.5–2.0)."),
    contexto: Optional[str] = Form(
        default=None,
        description="JSON com o contexto de percepção do robô (trigger, emotion, mudra...). "
                    "Se presente, a resposta RAG é reescrita pela persona do Buda via Ollama.",
    ),
):
    """
    Executa o pipeline completo de voz em uma única chamada:

    1. **STT** — transcreve o áudio com o Whisper.
    2. **LLM** — responde ao texto. Por padrão usa o caminho **RAG** (`/perguntar`),
       que recupera a resposta do dataset curado e é factualmente correto. Passe
       `modo=gerar` para usar a geração livre do modelo (mais fluente, porém sujeita
       a alucinações).
    3. **TTS** — sintetiza a resposta em áudio com o Kokoro.

    Retorna a transcrição, a resposta em texto e o áudio da resposta em base64.
    """
    orq = estado["orquestrador"]
    if orq is None:
        raise HTTPException(status_code=503, detail="Gateway indisponível.")

    modo_efetivo = (modo or estado["modo_padrao"]).strip().lower()
    voz_efetiva = voz or estado["voz"]
    inicio_total = time.time()

    contexto_robo: Optional[Dict[str, Any]] = None
    if contexto:
        try:
            contexto_robo = json.loads(contexto)
            contexto_robo.setdefault("trigger", "voice")
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Campo 'contexto' não é um JSON válido.")

    conteudo = await audio.read()
    if not conteudo:
        raise HTTPException(status_code=400, detail="Arquivo de áudio vazio.")

    try:
        # --- Etapa 1: STT ---
        t0 = time.time()
        transcricao = await orq.transcrever(
            audio=conteudo,
            nome_arquivo=audio.filename or "audio.wav",
            content_type=audio.content_type or "application/octet-stream",
            idioma=(idioma or "").strip().lower() or None,
        )
        t_stt = round(time.time() - t0, 2)

        texto_usuario = transcricao.get("texto", "").strip()
        if not texto_usuario:
            raise HTTPException(status_code=422, detail="Não foi possível reconhecer fala no áudio.")

        # --- Etapa 2: LLM (RAG ou geração) ---
        t0 = time.time()
        resposta_llm = await orq.responder(
            pergunta=texto_usuario,
            modo=modo_efetivo,
            top_k=estado["top_k"],
            parametros_geracao={},
            contexto=contexto_robo,
        )
        t_llm = round(time.time() - t0, 2)

        if modo_efetivo == "gerar":
            texto_resposta = resposta_llm.get("texto_gerado", "").strip()
            score, confiavel, fonte = None, None, None
        else:
            texto_resposta = resposta_llm.get("resposta", "").strip()
            score = resposta_llm.get("score")
            confiavel = resposta_llm.get("confiavel")
            # Repassa a cascata REAL do servidor (rag+ollama/rag_verbatim/...) em vez
            # de deixar o cliente cair no rótulo genérico "rag" (o modo de roteamento).
            fonte = resposta_llm.get("fonte")

        if not texto_resposta:
            raise HTTPException(status_code=502, detail="O modelo não retornou texto de resposta.")

        # --- Etapa 3: TTS ---
        t0 = time.time()
        texto_tts = texto_resposta
        velocidade_efetiva = velocidade
        if contexto_robo is not None:
            texto_tts = ajustar_pronuncia(texto_resposta)
            velocidade_efetiva = _velocidade_por_emocao(contexto_robo, velocidade)
        wav_bytes = await orq.sintetizar(
            texto=texto_tts, voz=voz_efetiva, velocidade=velocidade_efetiva
        )
        t_tts = round(time.time() - t0, 2)

        total = round(time.time() - inicio_total, 2)
        logger.info(
            f"/conversar ok modo={modo_efetivo} fonte={fonte} stt={t_stt}s llm={t_llm}s tts={t_tts}s "
            f"total={total}s | '{texto_usuario[:50]}' -> '{texto_resposta[:50]}'"
        )

        return ConversarResposta(
            transcricao=texto_usuario,
            idioma=transcricao.get("idioma", ""),
            resposta=texto_resposta,
            modo=modo_efetivo,
            fonte=fonte,
            score=score,
            confiavel=confiavel,
            audio_base64=base64.b64encode(wav_bytes).decode("ascii"),
            formato_audio="wav",
            tempos=Tempos(stt=t_stt, llm=t_llm, tts=t_tts, total=total),
        )

    except ErroServico as e:
        logger.error(f"Falha no serviço '{e.servico}': {e.detalhe}")
        raise HTTPException(status_code=502, detail=f"Falha no serviço '{e.servico}': {e.detalhe}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro no pipeline de voz: {e}")
        raise HTTPException(status_code=500, detail=f"Erro no pipeline de voz: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    porta = int(os.environ.get("PORTA", 8080))
    logger.info(f"Iniciando gateway de voz na porta {porta}...")
    uvicorn.run("src.gateway.servidor_voz:app", host="0.0.0.0", port=porta, log_level="info")
