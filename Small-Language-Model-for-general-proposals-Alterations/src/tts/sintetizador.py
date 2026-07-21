# =============================================================================
# tts/sintetizador.py — Núcleo de Síntese de Voz (Text-to-Speech)
# =============================================================================
# Encapsula o modelo Kokoro (KPipeline) e expõe uma interface simples para
# converter texto em áudio WAV. Mantém o pipeline carregado em memória.
#
# Kokoro gera áudio em 24 kHz, float32. Cada chamada pode produzir vários trechos
# (um por frase/segmento); concatenamos todos em um único sinal.
#
# Requisitos de sistema (instalados no Dockerfile.tts):
#   - espeak-ng  : fonemização de fallback usada pelo Kokoro
#   - libsndfile : leitura/escrita de WAV pelo soundfile
#
# Mapa de idioma → lang_code do Kokoro:
#   'a' = inglês americano   'b' = inglês britânico
#   'p' = português (brasil) 'e' = espanhol   'f' = francês ...
#
# Esta classe é independente do FastAPI para poder ser testada isoladamente.
# =============================================================================

import io
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Taxa de amostragem fixa do Kokoro.
TAXA_AMOSTRAGEM = 24000

# Voz e idioma padrão (inglês americano).
VOZ_PADRAO = "af_heart"
LANG_CODE_PADRAO = "a"


class Sintetizador:
    """
    Converte texto em áudio WAV usando o Kokoro.

    Uso:
        sintetizador = Sintetizador(lang_code="a", voz_padrao="af_heart")
        wav_bytes = sintetizador.sintetizar("Hello, world.")
    """

    def __init__(
        self,
        lang_code: str = LANG_CODE_PADRAO,
        voz_padrao: str = VOZ_PADRAO,
    ) -> None:
        """
        Args:
            lang_code: Código de idioma do Kokoro (ver mapa no cabeçalho).
            voz_padrao: Voz padrão usada quando a requisição não especifica uma.
        """
        from kokoro import KPipeline

        self.lang_code = lang_code
        self.voz_padrao = voz_padrao

        logger.info(f"Carregando Kokoro (lang_code='{lang_code}', voz='{voz_padrao}')...")
        self.pipeline = KPipeline(lang_code=lang_code)
        logger.info("Kokoro pronto.")

    def sintetizar(
        self,
        texto: str,
        voz: Optional[str] = None,
        velocidade: float = 1.0,
    ) -> bytes:
        """
        Sintetiza o texto em um arquivo WAV (16-bit PCM, 24 kHz, mono).

        Args:
            texto: Texto a ser falado.
            voz: Voz do Kokoro (ex.: "af_heart", "am_michael"). None usa a padrão.
            velocidade: Fator de velocidade da fala (1.0 = normal).

        Returns:
            Conteúdo do arquivo WAV como bytes, pronto para enviar/salvar.

        Raises:
            ValueError: Se o texto for vazio ou nenhum áudio for gerado.
        """
        import numpy as np
        import soundfile as sf

        texto = (texto or "").strip()
        if not texto:
            raise ValueError("Texto vazio: nada a sintetizar.")

        voz = voz or self.voz_padrao

        # O Kokoro produz um gerador de trechos (gs, ps, audio). Coletamos o áudio.
        trechos = []
        for _, _, audio in self.pipeline(texto, voice=voz, speed=velocidade):
            trechos.append(np.asarray(audio, dtype=np.float32))

        if not trechos:
            raise ValueError("Kokoro não gerou áudio para o texto fornecido.")

        sinal = np.concatenate(trechos)

        buffer = io.BytesIO()
        sf.write(buffer, sinal, TAXA_AMOSTRAGEM, format="WAV", subtype="PCM_16")
        wav_bytes = buffer.getvalue()

        logger.info(
            f"Síntese concluída: voz={voz} chars={len(texto)} "
            f"amostras={len(sinal)} bytes={len(wav_bytes)}"
        )
        return wav_bytes
