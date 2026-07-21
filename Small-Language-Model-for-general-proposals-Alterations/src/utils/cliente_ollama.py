# =============================================================================
# utils/cliente_ollama.py — Cliente HTTP para o Ollama (reescrita contextual)
# =============================================================================
# Usado pelo servidor para reescrever as respostas curadas do RAG com a persona
# do Buda, condicionadas ao contexto (emoção/mudra/gatilho). O Ollama roda no
# HOST (fora do compose); dentro do container use host.docker.internal.
#
# Env: OLLAMA_URL (default http://host.docker.internal:11434)
#      OLLAMA_MODELO (default qwen2.5:7b)
# =============================================================================

import logging
import os

import httpx

logger = logging.getLogger(__name__)

OLLAMA_URL_PADRAO = "http://host.docker.internal:11434"
OLLAMA_MODELO_PADRAO = "qwen2.5:7b"


class ErroOllama(Exception):
    """Falha ao chamar o Ollama (indisponível, timeout ou resposta inválida)."""


class ClienteOllama:
    """Cliente assíncrono mínimo para o endpoint /api/chat do Ollama."""

    def __init__(
        self,
        base_url: str | None = None,
        modelo: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_URL", OLLAMA_URL_PADRAO)).rstrip("/")
        self.modelo = modelo or os.environ.get("OLLAMA_MODELO", OLLAMA_MODELO_PADRAO)
        # Mantém o modelo residente na VRAM entre interações (default do Ollama
        # é descarregar após 5 min ociosos, adicionando ~3s ao próximo visitante).
        self.keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE", "2h")
        self.cliente = httpx.AsyncClient(timeout=timeout)

    async def fechar(self) -> None:
        await self.cliente.aclose()

    async def disponivel(self) -> bool:
        """True se o Ollama responde ao /api/tags."""
        try:
            r = await self.cliente.get(f"{self.base_url}/api/tags", timeout=3.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def reescrever(
        self,
        system: str,
        user: str,
        temperatura: float = 0.8,
        max_tokens: int = 90,
    ) -> str:
        """
        Envia system+user ao /api/chat (stream=False) e retorna o texto gerado.
        Levanta ErroOllama em qualquer falha — o chamador decide o fallback.
        """
        corpo = {
            "model": self.modelo,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperatura, "num_predict": max_tokens},
        }
        try:
            r = await self.cliente.post(f"{self.base_url}/api/chat", json=corpo)
            r.raise_for_status()
            texto = r.json().get("message", {}).get("content", "").strip()
        except httpx.HTTPError as e:
            raise ErroOllama(f"falha na chamada ao Ollama: {e}") from e
        except (KeyError, ValueError) as e:
            raise ErroOllama(f"resposta inesperada do Ollama: {e}") from e

        if not texto:
            raise ErroOllama("Ollama retornou texto vazio.")
        return texto
