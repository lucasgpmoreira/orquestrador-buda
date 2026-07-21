"""Client for the SLM voice gateway (proactive speech and voice conversation)."""

import base64
import json
import logging
from dataclasses import dataclass, field

import requests

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SLMReply:
    text: str
    source: str
    audio_wav: bytes | None
    timings: dict = field(default_factory=dict)
    transcription: str | None = None


class SLMClient:
    """Talks to the gateway: POST /interagir (proactive) and POST /conversar (voice)."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def interact(self, context: dict) -> SLMReply:
        """Proactive speech: sends the perception context, returns text + WAV audio."""
        r = self.session.post(
            f"{self.base_url}/interagir", json=context, timeout=self.timeout
        )
        r.raise_for_status()
        data = r.json()
        return SLMReply(
            text=data.get("texto", ""),
            source=data.get("fonte", ""),
            audio_wav=self._decode_audio(data),
            timings=data.get("tempos", {}),
        )

    def converse(
        self,
        wav_bytes: bytes,
        context: dict,
        voice: str | None = None,
        speed: float | None = None,
    ) -> SLMReply:
        """Voice turn: uploads the visitor's utterance to the full STT->RAG->TTS flow."""
        files = {"audio": ("utterance.wav", wav_bytes, "audio/wav")}
        data = {"idioma": "en", "contexto": json.dumps(context)}
        if voice:
            data["voz"] = voice
        if speed is not None:
            data["velocidade"] = str(speed)
        r = self.session.post(
            f"{self.base_url}/conversar", files=files, data=data, timeout=self.timeout
        )
        r.raise_for_status()
        payload = r.json()
        return SLMReply(
            text=payload.get("resposta", ""),
            source=payload.get("fonte") or payload.get("modo", ""),
            audio_wav=self._decode_audio(payload),
            timings=payload.get("tempos", {}),
            transcription=payload.get("transcricao"),
        )

    def health(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/saude", timeout=5.0)
            return r.status_code == 200
        except requests.RequestException:
            return False

    @staticmethod
    def _decode_audio(payload: dict) -> bytes | None:
        encoded = payload.get("audio_base64")
        if not encoded:
            return None
        try:
            return base64.b64decode(encoded)
        except (ValueError, TypeError):
            logger.warning("audio_base64 inválido na resposta do gateway.")
            return None
