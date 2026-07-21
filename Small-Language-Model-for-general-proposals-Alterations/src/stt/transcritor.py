# =============================================================================
# stt/transcritor.py — Núcleo de Transcrição de Áudio (Speech-to-Text)
# =============================================================================
# Encapsula o modelo Whisper (via faster-whisper) e expõe uma interface simples
# para transcrever áudio em texto. Mantém o modelo carregado em memória para
# reaproveitamento entre requisições.
#
# faster-whisper usa CTranslate2 + PyAV: NÃO requer o binário ffmpeg no sistema,
# pois decodifica o áudio internamente. Funciona em CPU (compute_type "int8") ou
# em GPU (dispositivo "cuda", compute_type "float16").
#
# Esta classe é deliberadamente independente do FastAPI para poder ser testada
# e reutilizada fora do servidor.
# =============================================================================

import logging
import os
import re
import string
from pathlib import Path
from typing import Any, Dict, Optional, Union

logger = logging.getLogger(__name__)

# Modelo Whisper padrão. Opções comuns (do menor/mais rápido ao maior/melhor):
#   "tiny", "base", "small", "medium", "large-v3"
MODELO_WHISPER_PADRAO = "medium"

# Acima deste no_speech_prob o segmento é tratado como NÃO-fala e descartado.
# Conservador (0.8) para não engolir fala curta/baixa real; baixe via env se
# ainda vazar alucinação sobre ruído. O Whisper só suprime quando no_speech_prob
# ALTO *e* logprob baixo — a legenda alucinada vem com logprob ALTO, então escapa
# desse critério e precisa deste corte independente + da blocklist abaixo.
_LIMIAR_NO_SPEECH = float(os.environ.get("STT_NO_SPEECH_MAX", "0.8"))

# Frases-legenda que o Whisper INVENTA sobre silêncio/ruído — artefatos de
# legendas de YouTube no material de treino (o clássico "Thank you for watching").
# Casadas pelo texto NORMALIZADO inteiro do segmento (não por substring), para não
# descartar uma fala real que apenas contenha "thank you".
# Ref.: github.com/openai/whisper/discussions/928
# NÃO inclui "thank you"/"bye" sozinhos: são despedidas reais de visitante. Só
# os artefatos de LEGENDA, que ninguém diz diante de uma estátua, mais o "you"
# solto (outro artefato clássico de silêncio, nunca um turno com sentido).
_FRASES_ALUCINADAS = frozenset(
    {
        "thank you for watching",
        "thank you for watching!",
        "thanks for watching",
        "thanks for watching!",
        "thank you very much for watching",
        "thank you so much for watching",
        "thank you for watching this video",
        "please subscribe",
        "please subscribe to my channel",
        "like and subscribe",
        "don't forget to subscribe",
        "see you in the next video",
        "see you next time",
        "subtitles by the amara.org community",
        "you",
    }
)


def _normalizar(texto: str) -> str:
    """Minúsculas, sem pontuação nas pontas e espaços colapsados — para casar
    contra a blocklist de alucinações independentemente de caixa/pontuação."""
    t = re.sub(r"\s+", " ", texto.strip().lower())
    return t.strip(string.punctuation + " ")


class Transcritor:
    """
    Transcreve áudio em texto usando o Whisper.

    Uso:
        transcritor = Transcritor(modelo="small", dispositivo="cpu")
        resultado = transcritor.transcrever("/tmp/audio.wav", idioma="en")
        print(resultado["texto"])
    """

    def __init__(
        self,
        modelo: str = MODELO_WHISPER_PADRAO,
        dispositivo: str = "cpu",
        compute_type: str = "int8",
        initial_prompt: Optional[str] = None,
    ) -> None:
        """
        Args:
            modelo: Nome/tamanho do modelo Whisper (ex.: "tiny", "base", "small").
            dispositivo: "cpu" ou "cuda".
            compute_type: Precisão do CTranslate2. Recomendado "int8" em CPU e
                "float16" em GPU.
            initial_prompt: Texto de contexto que enviesa a decodificação para um
                vocabulário conhecido (nomes próprios, jargão). Reduz erros em
                termos raros — ex.: sem isso o Whisper ouve "nirvana" como "a
                vana". Pode ser sobrescrito por chamada em `transcrever`.
        """
        from faster_whisper import WhisperModel

        self.nome_modelo = modelo
        self.dispositivo = dispositivo
        self.compute_type = compute_type
        self.initial_prompt = initial_prompt

        logger.info(
            f"Carregando Whisper '{modelo}' (dispositivo={dispositivo}, "
            f"compute_type={compute_type})..."
        )
        self.modelo = WhisperModel(modelo, device=dispositivo, compute_type=compute_type)
        logger.info("Whisper pronto.")

    def transcrever(
        self,
        audio: Union[str, Path],
        idioma: Optional[str] = None,
        beam_size: int = 5,
        initial_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Transcreve um arquivo de áudio em texto.

        Args:
            audio: Caminho para o arquivo de áudio (qualquer formato suportado
                pelo PyAV: wav, mp3, m4a, ogg, flac...).
            idioma: Código do idioma (ex.: "en", "pt"). Se None, o Whisper detecta
                automaticamente.
            beam_size: Largura do beam search (maior = mais preciso, mais lento).
            initial_prompt: Sobrescreve o `initial_prompt` do construtor para esta
                chamada (None = usa o padrão da instância).

        Returns:
            Dicionário com:
              - "texto": transcrição completa (string),
              - "idioma": idioma detectado/usado,
              - "duracao_segundos": duração do áudio,
              - "segmentos": lista de trechos com tempos de início/fim.
        """
        prompt = initial_prompt if initial_prompt is not None else self.initial_prompt
        segmentos_iter, info = self.modelo.transcribe(
            str(audio),
            language=idioma,
            beam_size=beam_size,
            initial_prompt=prompt,
            # Filtra silêncio/ruído antes de decodificar: evita que uma fala curta
            # seja "esticada" em frases inventadas (a causa do 'a vana').
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            # Cada fala do visitante é independente: não condicionar no texto
            # anterior corta outra fonte de alucinação em áudio curto.
            condition_on_previous_text=False,
        )

        segmentos = []
        partes_texto = []
        for seg in segmentos_iter:
            texto_seg = seg.text.strip()
            if not texto_seg:
                continue

            # 1) Segmento sobre não-fala (ruído/silêncio que o VAD deixou passar):
            #    o Whisper tende a "inventar" texto aqui.
            no_speech = getattr(seg, "no_speech_prob", 0.0) or 0.0
            if no_speech > _LIMIAR_NO_SPEECH:
                logger.info(
                    f"Segmento ignorado (no_speech_prob={no_speech:.2f} > "
                    f"{_LIMIAR_NO_SPEECH}): {texto_seg!r}"
                )
                continue

            # 2) Alucinação de legenda conhecida ("thank you for watching" etc.).
            if _normalizar(texto_seg) in _FRASES_ALUCINADAS:
                logger.info(f"Segmento ignorado (alucinação de legenda): {texto_seg!r}")
                continue

            partes_texto.append(texto_seg)
            segmentos.append(
                {"inicio": round(seg.start, 2), "fim": round(seg.end, 2), "texto": texto_seg}
            )

        texto = " ".join(partes_texto).strip()

        # Rede de segurança: se, após juntar, a transcrição inteira é só uma
        # frase-legenda, descarta — cai no caminho "não entendi" do gateway.
        if _normalizar(texto) in _FRASES_ALUCINADAS:
            logger.info(f"Transcrição inteira descartada (alucinação de legenda): {texto!r}")
            texto = ""
            segmentos = []

        logger.info(
            f"Transcrição concluída: idioma={info.language} "
            f"duração={info.duration:.1f}s chars={len(texto)}"
        )

        return {
            "texto": texto,
            "idioma": info.language,
            "duracao_segundos": round(float(info.duration), 2),
            "segmentos": segmentos,
        }
