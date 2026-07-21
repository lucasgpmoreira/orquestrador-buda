"""Earcons (audible cues) sintetizados localmente para dar ritmo à interação.

São toques curtos e quentes, tipo marimba/kalimba, gerados em numpy (sem
arquivos, sem ida ao servidor), tocados nas junções silenciosas da conversa
para o visitante sempre saber o que está acontecendo: que foi notado, que é a
vez dele de falar, que foi entendido.

Todos os cues são curtos (~0.3–0.8s) e tocados de forma BLOQUEANTE de propósito:
assim não se sobrepõem à fala (TTS) nem vazam para o microfone como se fossem
voz. A latência é desprezível e é justamente o som que preenche a espera.
"""

import logging

import numpy as np
import sounddevice as sd

from src.config import AUDIO_DEVICE, AUDIO_ENABLED

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 22050
_PEAK = 0.28  # amplitude serena, longe do clip


def _note(freq: float, duration: float, tau: float, sample_rate: int = _SAMPLE_RATE) -> np.ndarray:
    """Uma nota de marimba: fundamental quente + parcial de madeira que some rápido.

    `tau` controla o quão rápido a nota morre (menor = mais 'toc' seco, maior =
    mais cauda). O ataque tem uma rampa de 5ms para não estalar.
    """
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate

    # A fundamental sustenta o corpo da nota; o parcial ~3.9x (típico de barra
    # de marimba) decai bem mais rápido e vira só o "toc" de madeira do ataque.
    tom = (
        1.00 * np.sin(2 * np.pi * freq * t) * np.exp(-t / tau)
        + 0.30 * np.sin(2 * np.pi * (freq * 3.93) * t) * np.exp(-t / (tau * 0.18))
    )

    # Ataque suave (5ms) para remover o clique inicial.
    attack = int(sample_rate * 0.005)
    if attack > 0:
        tom[:attack] *= np.linspace(0.0, 1.0, attack)

    return tom


def _sequence(notes: list[tuple[float, float, float]], gap: float = 0.06) -> np.ndarray:
    """Encadeia notas em sequência (freq, dur, tau) com um pequeno respiro entre elas."""
    partes: list[np.ndarray] = []
    silencio = np.zeros(int(_SAMPLE_RATE * gap))
    for freq, dur, tau in notes:
        partes.append(_note(freq, dur, tau))
        partes.append(silencio)
    sinal = np.concatenate(partes)
    pico = float(np.max(np.abs(sinal))) or 1.0
    return (sinal / pico * _PEAK).astype(np.float32)


def _hum(freq: float, duration: float, sample_rate: int = _SAMPLE_RATE) -> np.ndarray:
    """Um 'mmm' contemplativo: hum grave, sustentado, com leve tremolo e caudas suaves.

    Diferente das notas de marimba (que decaem), este é sustentado para tocar de
    fundo enquanto o servidor processa. Amplitude baixa (fica *sob* a cena, não
    chama atenção) e ataque/liberação longos para não estalar se for cortado.
    """
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate

    tom = (
        1.00 * np.sin(2 * np.pi * freq * t)
        + 0.40 * np.sin(2 * np.pi * (freq * 2.0) * t)
        + 0.18 * np.sin(2 * np.pi * (freq * 1.5) * t)
    )
    tremolo = 1.0 + 0.12 * np.sin(2 * np.pi * 4.5 * t)  # dá o balanço de "hmm-mm"

    envelope = np.ones(n)
    ataque = int(sample_rate * 0.12)
    liberacao = int(sample_rate * 0.35)
    if ataque > 0:
        envelope[:ataque] = np.linspace(0.0, 1.0, ataque)
    if liberacao > 0:
        envelope[-liberacao:] = np.linspace(1.0, 0.0, liberacao)

    sinal = tom * tremolo * envelope
    pico = float(np.max(np.abs(sinal))) or 1.0
    return (sinal / pico * 0.16).astype(np.float32)  # mais baixo que os earcons


# Cada cue é um toque distinto — o visitante aprende o "vocabulário" em segundos.
#   NOTICED    : uma nota clara e serena     -> "eu te vejo"
#   YOUR_TURN  : duas notas ascendentes      -> "pode falar"
#   GOT_IT     : um toque curto e alto       -> "captei sua fala"
#   DIDNT_GET  : duas notas descendentes     -> "não entendi, de novo"
#   FAREWELL   : três notas descendentes     -> "vá em paz"
#   THINKING   : um 'mmm' grave sustentado    -> "estou refletindo" (toca de fundo)
NOTICED = "noticed"
YOUR_TURN = "your_turn"
GOT_IT = "got_it"
DIDNT_GET = "didnt_get"
FAREWELL = "farewell"
THINKING = "thinking"

_CUES: dict[str, np.ndarray] = {
    NOTICED: _sequence([(528.0, 0.70, 0.22)]),
    YOUR_TURN: _sequence([(587.33, 0.26, 0.12), (783.99, 0.34, 0.16)]),
    GOT_IT: _sequence([(880.0, 0.22, 0.08)]),
    DIDNT_GET: _sequence([(440.0, 0.28, 0.14), (349.23, 0.34, 0.16)]),
    FAREWELL: _sequence([(660.0, 0.34, 0.20), (528.0, 0.34, 0.22), (396.0, 0.55, 0.28)]),
    THINKING: _hum(196.0, 2.6),
}


def play_cue(name: str, device: str | None = AUDIO_DEVICE) -> None:
    """Toca um earcon pelo nome (bloqueante). Silencioso se o áudio está off."""
    if not AUDIO_ENABLED:
        return
    sinal = _CUES.get(name)
    if sinal is None:
        return
    try:
        sd.play(sinal, samplerate=_SAMPLE_RATE, device=device)
        sd.wait()
    except Exception as error:  # noqa: BLE001 - um cue nunca deve derrubar a interação
        logger.warning(f"Falha ao tocar o cue '{name}': {error}")


def start_cue(name: str, device: str | None = AUDIO_DEVICE, loop: bool = False) -> None:
    """Começa a tocar um cue SEM bloquear (ex.: o hum de 'pensando' de fundo).

    Retorna imediatamente; o som segue tocando enquanto o chamador trabalha.
    Com `loop=True` repete até `stop_cue()` — assim cobre esperas de duração
    imprevisível (latência de rede + processamento), não só o comprimento do
    buffer. O hum começa e termina perto do zero, então o laço soa contínuo
    ("hmm… hmm…"). Corte com `stop_cue()`.
    """
    if not AUDIO_ENABLED:
        return
    sinal = _CUES.get(name)
    if sinal is None:
        return
    try:
        sd.play(sinal, samplerate=_SAMPLE_RATE, device=device, loop=loop)
    except Exception as error:  # noqa: BLE001 - um cue nunca deve derrubar a interação
        logger.warning(f"Falha ao iniciar o cue '{name}': {error}")


def stop_cue() -> None:
    """Interrompe qualquer cue não-bloqueante em andamento (no-op se nada toca)."""
    try:
        sd.stop()
    except Exception as error:  # noqa: BLE001
        logger.warning(f"Falha ao parar o cue: {error}")
