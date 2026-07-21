# =============================================================================
# utils/memoria.py — Memória curta anti-repetição (RAM, por processo)
# =============================================================================
# Guarda as últimas respostas por chave ("mudra:Dhyana", "gaze", "voice") para
# alimentar a avoid-list do prompt, e rotaciona os temas de reflexão do gatilho
# de olhar sem repetir até esgotar o ciclo. Sem persistência: reiniciar o
# serviço zera a memória, o que é aceitável para a mostra.
# =============================================================================

import random
from collections import defaultdict, deque
from threading import Lock
from typing import Deque, Dict, List

from src.utils.prompts import TEMAS_REFLEXAO


class MemoriaInteracao:
    """Memória em RAM das últimas respostas e rotação de temas de reflexão."""

    def __init__(self, max_por_chave: int = 5) -> None:
        self._lock = Lock()
        self._respostas: Dict[str, Deque[str]] = defaultdict(
            lambda: deque(maxlen=max_por_chave)
        )
        self._ciclo_temas: List[str] = []

    def registrar(self, chave: str, resposta: str) -> None:
        with self._lock:
            self._respostas[chave].append(resposta)

    def recentes(self, chave: str) -> List[str]:
        with self._lock:
            return list(self._respostas[chave])

    def proximo_tema(self) -> str:
        """Próximo tema do ciclo embaralhado; reembaralha quando esgota."""
        with self._lock:
            if not self._ciclo_temas:
                self._ciclo_temas = random.sample(TEMAS_REFLEXAO, len(TEMAS_REFLEXAO))
            return self._ciclo_temas.pop()
