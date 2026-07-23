"""Controle dos servos do Buda — gestos disparados pela máquina de estados.

Adaptado do diagnóstico `servos.py` (raiz do BUDA-SW): reaproveita o mesmo
`SERVO_MAP` (servo_config.py, na Pi) e a mesma easing segura (`move_smooth`,
que faz CLAMP nos limites de cada junta — não dá pra forçar o servo além do
range) + o acoplamento cintura→braços. NÃO traz o sonar/câmera/som daquele
script: câmera, áudio e gatilho já são do attention-aware-toy; aqui é só o corpo.

Desenho de arquitetura (igual ao moktak):
- Degrada pra NO-OP se o hardware/config não existem (roda no pop-os p/ dev, e
  na Pi sem I2C, sem quebrar) — controlado por SERVOS_ENABLED + import protegido.
- Os gestos rodam numa THREAD própria: o Conductor só ENFILEIRA (perform), sem
  bloquear a fala/os cues. Um gesto por vez; um novo substitui o pendente.
- No stop_event (desligamento) volta pra home e encerra.

Mapa das juntas (limites em servo_config.py, ± em torno do home):
    0: head (±30)  1: left_arm (±15)  2: left_forearm (±15)
    3: right_arm (±15)  4: right_hand (±45)  5: waist (±50)
"""

import logging
import math
import time
from queue import Empty, Queue
from threading import Thread

logger = logging.getLogger(__name__)

# Acoplamento cintura→braços (do servos.py original): mover a cintura levanta
# os dois braços ARM_LIFT_DEG acima do home logo depois.
WAIST_CHANNEL = 5
LEFT_ARM_CHANNEL = 1
RIGHT_ARM_CHANNEL = 3
ARM_LIFT_DEG = 5

INTERP_STEPS = 40
MIN_MOVE_DURATION = 0.15  # s — piso p/ um micro-movimento não virar salto

# Gestos como OFFSETS (graus) a partir do home de cada canal. Ficam DENTRO dos
# ±limites das juntas; o move_smooth ainda faz clamp por garantia. Conservador de
# propósito — calibre no robô real. head é PAN (giro), não nod.
_GESTURES: dict[str, list[tuple[int, float]]] = {
    # "eu te vejo": vira a cabeça pro visitante, inclina o tronco (braços sobem
    # via acoplamento da cintura) e ergue de leve a mão direita numa saudação —
    # movimento sereno (levanta e assenta), não um aceno agitado. O rest() no fim
    # da sessão devolve a mão ao home.
    "greet": [(0, -18.0), (5, -12.0), (4, 22.0), (4, 8.0)],
    # postura atenta: orienta a cabeça de leve e assenta o tronco.
    "listen": [(0, -6.0), (5, 0.0)],
    # despedida: uma leve reverência com a cintura, depois repouso.
    "farewell": [(5, -12.0), (5, 0.0)],
}


class ServoController:
    """Move os servos do Buda em gestos nomeados, sem bloquear o Conductor."""

    def __init__(self, stop_event, enabled: bool = True) -> None:
        self._stop = stop_event
        self._queue: Queue[str] = Queue()
        self._kit = None
        self._servo_map = None
        self._current: dict[int, float] = {}
        self.enabled = False

        if not enabled:
            logger.info("Servos desligados por configuração (SERVOS_ENABLED=0).")
            return
        try:
            from adafruit_servokit import ServoKit  # hardware (Pi + I2C)
            from servo_config import SERVO_MAP       # config real do robô (na Pi)

            self._kit = ServoKit(channels=16)
            self._servo_map = SERVO_MAP
            self.enabled = True
        except Exception as error:  # noqa: BLE001 - sem hardware/config = NO-OP
            logger.info(f"Servos indisponíveis ({error}); seguindo sem mover o corpo.")
            return

        # Homing inicial + thread que consome os gestos.
        self._home_all()
        self._thread = Thread(target=self._worker, name="servo-worker", daemon=True)
        self._thread.start()

    # -- API pública (não bloqueia) ---------------------------------------

    def perform(self, gesture: str) -> None:
        """Enfileira um gesto nomeado. No-op se desligado ou nome desconhecido."""
        if not self.enabled or gesture not in _GESTURES:
            return
        self._queue.put(gesture)

    def rest(self) -> None:
        """Volta ao repouso (home). No-op se desligado."""
        if not self.enabled:
            return
        self._queue.put("__home__")

    # -- Thread de execução -----------------------------------------------

    def _worker(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    gesture = self._queue.get(timeout=0.2)
                except Empty:
                    continue
                if gesture == "__home__":
                    self._home_all()
                    continue
                for channel, offset in _GESTURES[gesture]:
                    if self._stop.is_set():
                        break
                    home = self._servo_map[channel]["home"]
                    self._move_smooth(channel, home + offset, reason=gesture)
        finally:
            self._home_all()  # desligou: devolve o corpo ao repouso

    # -- Primitivas (portadas do servos.py, com clamp e acoplamento) ------

    def _move_smooth(self, channel: int, target_angle: float, reason: str = "") -> None:
        cfg = self._servo_map[channel]
        start = self._current.get(channel, cfg["home"])
        target = max(cfg["min_angle"], min(cfg["max_angle"], target_angle))
        delta = target - start
        duration = max(MIN_MOVE_DURATION, abs(delta) / cfg["speed_deg_s"])

        if delta != 0:
            delay = duration / INTERP_STEPS
            for i in range(1, INTERP_STEPS + 1):
                if self._stop.is_set():
                    break
                t = i / INTERP_STEPS
                eased = 0.5 - 0.5 * math.cos(math.pi * t)  # S-curve (ease in/out)
                try:
                    self._kit.servo[channel].angle = start + delta * eased
                except Exception as error:  # noqa: BLE001 - servo nunca derruba a interação
                    logger.warning(f"Falha no servo {channel}: {error}")
                    break
                time.sleep(delay)

        self._current[channel] = target

        # Acoplamento: mover a cintura levanta os dois braços.
        if channel == WAIST_CHANNEL:
            self._move_smooth(
                LEFT_ARM_CHANNEL,
                self._servo_map[LEFT_ARM_CHANNEL]["home"] + ARM_LIFT_DEG,
                reason="lift w/ waist",
            )
            self._move_smooth(
                RIGHT_ARM_CHANNEL,
                self._servo_map[RIGHT_ARM_CHANNEL]["home"] + ARM_LIFT_DEG,
                reason="lift w/ waist",
            )

    def _home_all(self) -> None:
        if not self.enabled:
            return
        for channel, cfg in self._servo_map.items():
            self._move_smooth(channel, cfg["home"], reason="home")
