"""Temporal filtering for attention scores."""

from enum import IntEnum


class AttentionState(IntEnum):
    """Ordered levels of visual attention detected in the current frame."""

    NO_FACE = 0
    FACE_DETECTED = 1
    LOOKING_BRIEFLY = 2
    DISTRACTED = 3
    ATTENDING = 4

    @classmethod
    def classify(
        cls, score: float, face_detected: bool, threshold: float = 0.70
    ) -> "AttentionState":
        """Map face presence and attention score to a discrete state.

        `threshold` é o corte para ATTENDING (o gatilho de gaze), vindo do
        ATTENTION_THRESHOLD — menor = dispara mais fácil. As faixas abaixo só
        colorem o painel de debug.
        """
        if not face_detected:
            return cls.NO_FACE
        if score >= threshold:
            return cls.ATTENDING
        if score > 0.50:
            return cls.DISTRACTED
        if score > 0.30:
            return cls.LOOKING_BRIEFLY
        return cls.FACE_DETECTED


class GazeDurationTracker:
    """Tempo contínuo em ATTENDING, tolerando micro-interrupções.

    Um limiar de olhar MAIOR (para o gaze ser um olhar deliberado, não um relance)
    só é atingível se piscadas e ruído da detecção não zerarem o contador. `grace`
    é a folga: quedas de atenção mais curtas que isso não resetam o tempo já
    acumulado — o cronômetro congela e retoma quando o olhar volta. Só uma
    ausência maior que `grace` (a pessoa realmente desviou) começa do zero.
    """

    def __init__(self, grace: float = 0.4) -> None:
        self._started_at: float | None = None
        self._last_attending_at: float | None = None
        self._grace = grace

    def update(self, state: AttentionState, timestamp: float) -> float:
        """Return current attentive-gaze duration in seconds (grace-tolerant)."""
        if state is AttentionState.ATTENDING:
            retomou_a_tempo = (
                self._last_attending_at is not None
                and timestamp - self._last_attending_at <= self._grace
            )
            if self._started_at is None or not retomou_a_tempo:
                self._started_at = timestamp  # nova sessão de olhar
            self._last_attending_at = timestamp
            return max(0.0, timestamp - self._started_at)

        # Não está atendendo: se a queda foi curta, CONGELA o acumulado (piscada,
        # jitter). Só zera se a ausência passou de `grace`.
        if (
            self._started_at is not None
            and self._last_attending_at is not None
            and timestamp - self._last_attending_at <= self._grace
        ):
            return max(0.0, self._last_attending_at - self._started_at)

        self._started_at = None
        self._last_attending_at = None
        return 0.0


class SustainedAttentionTracker:
    """Detect when a score stays above a threshold for a minimum duration."""

    def __init__(self, threshold: float = 0.70, minimum_duration: float = 1) -> None:
        self.threshold = threshold
        self.minimum_duration = minimum_duration
        self._attention_started_at: float | None = None

    def update(self, score: float, timestamp: float) -> bool:
        """Return whether attention has been sustained long enough."""
        if score <= self.threshold:
            self._attention_started_at = None
            return False

        if self._attention_started_at is None:
            self._attention_started_at = timestamp

        return timestamp - self._attention_started_at >= self.minimum_duration


class AttentionSessionGate:
    """Allow one interaction until attention has been absent long enough."""

    def __init__(self, threshold: float = 0.7, release_duration: float = 1.0) -> None:
        self.threshold = threshold
        self.release_duration = release_duration
        self._handled = False
        self._attention_lost_at: float | None = None

    def update(
        self,
        score: float,
        timestamp: float,
        sustained_attention: bool,
    ) -> bool:
        """Return true once for each distinct sustained-attention session."""
        if score > self.threshold:
            self._attention_lost_at = None
        elif self._attention_lost_at is None:
            self._attention_lost_at = timestamp
        elif timestamp - self._attention_lost_at >= self.release_duration:
            self._handled = False

        if sustained_attention and not self._handled:
            self._handled = True
            return True
        return False
