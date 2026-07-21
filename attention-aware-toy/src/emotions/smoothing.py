"""Suavização temporal da expressão aparente.

A leitura por frame dos blendshapes oscila (um sorriso pisca, o rótulo troca por
um frame). Se a batida do moktak seguisse essa leitura crua, o andamento pularia
sem parar. O `EmotionSmoother` mantém uma janela curta das leituras recentes e
devolve o rótulo dominante — dando estabilidade (histerese natural) para o ritmo
só mudar quando a expressão *de fato* muda e se sustenta.
"""

from collections import deque

from .types import EmotionState


class EmotionSmoother:
    """Voto ponderado pela confiança sobre uma janela de tempo deslizante."""

    def __init__(self, window_seconds: float = 1.2) -> None:
        self._window = window_seconds
        self._buffer: deque[tuple[float, EmotionState | None]] = deque()

    def update(self, state: EmotionState | None, now: float) -> EmotionState | None:
        """Adiciona a leitura crua de `now` e devolve a expressão suavizada.

        `None` (sem rosto) também entra na janela: se as leituras recentes são
        majoritariamente sem rosto, o suavizado é `None`.
        """
        self._buffer.append((now, state))
        cutoff = now - self._window
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

        # Soma a confiança por rótulo; o rótulo com maior peso vence.
        pesos: dict[str, float] = {}
        confiancas: dict[str, list[float]] = {}
        recente_por_rotulo: dict[str, EmotionState] = {}
        for _, leitura in self._buffer:
            if leitura is None:
                continue
            pesos[leitura.label] = pesos.get(leitura.label, 0.0) + leitura.confidence
            confiancas.setdefault(leitura.label, []).append(leitura.confidence)
            recente_por_rotulo[leitura.label] = leitura

        if not pesos:
            return None

        rotulo = max(pesos, key=pesos.get)
        media = sum(confiancas[rotulo]) / len(confiancas[rotulo])
        # Reaproveita os blendshapes da leitura mais recente desse rótulo, para o
        # painel de blendshapes continuar informativo.
        return EmotionState(
            label=rotulo,
            confidence=media,
            blendshapes=recente_por_rotulo[rotulo].blendshapes,
        )
