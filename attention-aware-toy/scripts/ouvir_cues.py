"""Audiciona os earcons (cues) da interação, um por um, com rótulo.

Uso:
    python scripts/ouvir_cues.py            # toca todos, na ordem da conversa
    python scripts/ouvir_cues.py noticed    # toca só um

Serve para calibrar a estética sonora sem subir o robô inteiro.
"""

import sys
import time
from pathlib import Path

# Permite rodar como `python scripts/ouvir_cues.py` (raiz do projeto no path).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio import cues, play_cue  # noqa: E402

# Ordem em que aparecem numa conversa real, com o que cada um comunica.
ROTEIRO = [
    (cues.NOTICED, "notado — o gatilho disparou, 'eu te vejo'"),
    (cues.YOUR_TURN, "sua vez — entrou em escuta, 'pode falar'"),
    (cues.GOT_IT, "captei — sua fala foi gravada"),
    (cues.DIDNT_GET, "não entendi — fala não reconhecida, de novo"),
    (cues.FAREWELL, "despedida — fim da conversa, 'vá em paz'"),
]


def main() -> None:
    alvo = sys.argv[1] if len(sys.argv) > 1 else None
    for nome, descricao in ROTEIRO:
        if alvo and nome != alvo:
            continue
        print(f"🔔 {nome:10s} — {descricao}")
        play_cue(nome)
        time.sleep(0.8)


if __name__ == "__main__":
    main()
