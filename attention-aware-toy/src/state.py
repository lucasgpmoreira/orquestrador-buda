"""Primitivas de estado compartilhadas entre o loop de câmera e o orquestrador.

Reúne o que antes vivia no topo do `app.py`: os pacotes de percepção (frame,
atenção, emoção, evento, sonda de mudra), o armazenamento thread-safe de "último
valor", o portão de interação (gate) e o painel de estado (StatusBoard) com as
fases da máquina de estados. Assim tanto o `app.py` (produtores) quanto o
`Conductor` (consumidor) importam daqui, sem dependência circular.
"""

from dataclasses import dataclass
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from src.attention import AttentionResult, AttentionState
from src.clients import MudraDetection
from src.emotions import EmotionState


# =============================================================================
# Pacotes de percepção trocados entre as threads
# =============================================================================


@dataclass(frozen=True)
class FramePacket:
    frame: NDArray[np.uint8]
    timestamp: float


@dataclass(frozen=True)
class AttentionPacket:
    result: AttentionResult
    state: AttentionState
    gaze_duration: float


@dataclass(frozen=True)
class EmotionSnapshot:
    frame: NDArray[np.uint8]
    emotion: EmotionState | None


@dataclass(frozen=True)
class InteractionEvent:
    trigger: str  # "gaze" | "mudra"
    frame: NDArray[np.uint8]
    timestamp: float
    mudra: MudraDetection | None = None


@dataclass(frozen=True)
class MudraProbe:
    """Estado ao vivo da detecção de mudra, para o debug visual na câmera.

    O mudra não é gatilho — é tempero da fala do gaze — então a sonda é puramente
    informativa (sem contagem de disparo)."""
    status: str  # "sampling" | "no_face" | "no_hand"
    label: str | None = None
    probability: float = 0.0
    topk: tuple = ()  # [(label, prob), ...] além do top-1
    hands: tuple = ()  # 21 pontos [x, y] normalizados por mão, vindos da API
    n_hands: int = 0


class LatestValue:
    """Thread-safe single-slot storage for live video state."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._value = None

    def set(self, value) -> None:
        with self._lock:
            self._value = value

    def get(self):
        with self._lock:
            return self._value


class InteractionGate:
    """Shared gating between the gaze and mudra triggers.

    Enforces the global cooldown, blocks new triggers while the robot is in an
    interaction (speaking/listening), and lets a mudra trigger replace a still
    pending gaze event — never the other way around.
    """

    def __init__(self, cooldown: float) -> None:
        self._lock = Lock()
        self._cooldown = cooldown
        self._last_interaction_at = float("-inf")
        self._busy = False
        self._pending_trigger: str | None = None

    def try_acquire(self, trigger: str, now: float) -> bool:
        with self._lock:
            if self._busy:
                return False
            if self._pending_trigger is not None:
                if trigger == "mudra" and self._pending_trigger == "gaze":
                    self._pending_trigger = trigger
                    return True
                return False
            if now - self._last_interaction_at < self._cooldown:
                return False
            self._pending_trigger = trigger
            return True

    def start(self) -> None:
        with self._lock:
            self._busy = True
            self._pending_trigger = None

    def release(self, now: float) -> None:
        with self._lock:
            self._busy = False
            self._last_interaction_at = now

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def cooldown_remaining(self, now: float) -> float:
        """Segundos restantes de cooldown (0 se livre para disparar)."""
        with self._lock:
            if self._busy:
                return 0.0
            return max(0.0, self._cooldown - (now - self._last_interaction_at))


# =============================================================================
# Fases da máquina de estados + painel de estado (HUD)
# =============================================================================

# Fases ativas da interação, definidas pelo Conductor e desenhadas pelo loop.
PHASE_IDLE = "IDLE"
PHASE_THINKING = "THINKING"
PHASE_SPEAKING = "SPEAKING"
PHASE_LISTENING = "LISTENING"


class StatusBoard:
    """Estado compartilhado do robô, atualizado pelo Conductor e desenhado pelo
    loop principal. Torna visível o que antes só existia em prints."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.phase = PHASE_IDLE
        self.trigger: str | None = None
        self.last_speech = ""
        self.visitor_said = ""
        self.interaction_count = 0
        # Afeto lido e ritmo do moktak — para o painel de debug tornar visível
        # como a expressão aparente vira andamento da batida.
        self.emotion_label: str | None = None
        self.emotion_confidence = 0.0
        self.moktak_on = False       # módulo ligado (há player); senão é o hum
        self.moktak_playing = False  # batida (ou hum) soando agora
        self.moktak_bpm = 0.0
        self.moktak_gain = 0.0

    def update(self, **kwargs) -> None:
        with self._lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "phase": self.phase,
                "trigger": self.trigger,
                "last_speech": self.last_speech,
                "visitor_said": self.visitor_said,
                "interaction_count": self.interaction_count,
                "emotion_label": self.emotion_label,
                "emotion_confidence": self.emotion_confidence,
                "moktak_on": self.moktak_on,
                "moktak_playing": self.moktak_playing,
                "moktak_bpm": self.moktak_bpm,
                "moktak_gain": self.moktak_gain,
            }
