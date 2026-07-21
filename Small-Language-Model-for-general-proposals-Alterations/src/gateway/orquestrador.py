# =============================================================================
# gateway/orquestrador.py — Cliente que encadeia os microsserviços de voz
# =============================================================================
# Responsável por chamar, na ordem, os três serviços que compõem o pipeline de
# voz, sem conhecer detalhes internos de cada um (apenas seus contratos HTTP):
#
#   1. STT  (Whisper)  /transcrever : áudio  -> texto
#   2. LLM  (servidor) /perguntar   : texto  -> resposta (RAG, factual)
#                      /gerar       : texto  -> resposta (geração, criativa)
#   3. TTS  (Kokoro)   /falar       : texto  -> áudio WAV
#
# Mantém um único httpx.AsyncClient reutilizável. É independente do FastAPI para
# poder ser testado isoladamente.
# =============================================================================

import logging
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)


class ErroServico(Exception):
    """Erro ao chamar um dos microsserviços do pipeline."""

    def __init__(self, servico: str, detalhe: str):
        self.servico = servico
        self.detalhe = detalhe
        super().__init__(f"[{servico}] {detalhe}")


class Orquestrador:
    """
    Encadeia STT -> LLM -> TTS chamando os serviços via HTTP.

    Uso:
        orq = Orquestrador(stt_url=..., llm_url=..., tts_url=...)
        resultado = await orq.conversar(audio_bytes, "fala.wav", "audio/wav")
        await orq.fechar()
    """

    def __init__(
        self,
        stt_url: str,
        llm_url: str,
        tts_url: str,
        timeout: float = 120.0,
    ) -> None:
        self.stt_url = stt_url.rstrip("/")
        self.llm_url = llm_url.rstrip("/")
        self.tts_url = tts_url.rstrip("/")
        self.cliente = httpx.AsyncClient(timeout=timeout)

    async def fechar(self) -> None:
        """Fecha o cliente HTTP subjacente."""
        await self.cliente.aclose()

    # ------------------------------------------------------------------ etapas

    async def transcrever(
        self, audio: bytes, nome_arquivo: str, content_type: str, idioma: Optional[str]
    ) -> Dict[str, Any]:
        """Etapa 1: envia o áudio ao serviço STT e retorna o JSON da transcrição."""
        files = {"audio": (nome_arquivo, audio, content_type)}
        data = {"idioma": idioma} if idioma else {}
        try:
            r = await self.cliente.post(f"{self.stt_url}/transcrever", files=files, data=data)
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ErroServico("stt", f"{e.response.status_code}: {e.response.text[:200]}")
        except httpx.HTTPError as e:
            raise ErroServico("stt", f"falha de conexão: {e}")
        return r.json()

    async def responder(
        self,
        pergunta: str,
        modo: str,
        top_k: int,
        parametros_geracao: Dict[str, Any],
        contexto: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Etapa 2: envia o texto ao serviço LLM.

        modo="rag"   -> /perguntar (resposta factual recuperada do dataset;
                        com `contexto`, reescrita pela persona do Buda via Ollama)
        modo="gerar" -> /gerar     (resposta gerada pelo modelo)
        """
        if modo == "gerar":
            corpo = {"prompt": pergunta, **parametros_geracao}
            endpoint = f"{self.llm_url}/gerar"
        else:
            corpo = {"pergunta": pergunta, "top_k": top_k}
            if contexto:
                corpo["contexto"] = contexto
            endpoint = f"{self.llm_url}/perguntar"

        try:
            r = await self.cliente.post(endpoint, json=corpo)
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ErroServico("llm", f"{e.response.status_code}: {e.response.text[:200]}")
        except httpx.HTTPError as e:
            raise ErroServico("llm", f"falha de conexão: {e}")
        return r.json()

    async def interagir(self, contexto: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fala proativa do robô: envia o contexto de percepção (gatilho, emoção,
        mudra) ao /interagir do servidor LLM e retorna {texto, fonte, ...}.
        """
        try:
            r = await self.cliente.post(f"{self.llm_url}/interagir", json=contexto)
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ErroServico("llm", f"{e.response.status_code}: {e.response.text[:200]}")
        except httpx.HTTPError as e:
            raise ErroServico("llm", f"falha de conexão: {e}")
        return r.json()

    async def sintetizar(
        self, texto: str, voz: Optional[str], velocidade: float
    ) -> bytes:
        """Etapa 3: envia o texto ao serviço TTS e retorna os bytes do WAV."""
        corpo: Dict[str, Any] = {"texto": texto, "velocidade": velocidade}
        if voz:
            corpo["voz"] = voz
        try:
            r = await self.cliente.post(f"{self.tts_url}/falar", json=corpo)
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ErroServico("tts", f"{e.response.status_code}: {e.response.text[:200]}")
        except httpx.HTTPError as e:
            raise ErroServico("tts", f"falha de conexão: {e}")
        return r.content

    # ----------------------------------------------------------------- saúde

    async def saude_dos_servicos(self) -> Dict[str, bool]:
        """Consulta /saude de cada serviço; retorna um mapa serviço -> disponível."""
        alvos = {"stt": self.stt_url, "llm": self.llm_url, "tts": self.tts_url}
        status: Dict[str, bool] = {}
        for nome, url in alvos.items():
            try:
                r = await self.cliente.get(f"{url}/saude", timeout=5.0)
                status[nome] = r.status_code == 200
            except httpx.HTTPError:
                status[nome] = False
        return status
