"""Toca o moktak (목탁) — a batida de madeira que dá pulso à interação.

Portado do branch `moktak` do attention-aware-toy. Lá havia uma thread própria
tocando batida por batida; aqui o modelo é o mesmo do resto do robô — UMA fonte
de som por vez, `sd.play` — porque os earcons e a fala do Kokoro já disputam o
mesmo device, e duas threads brigando por ele dão estouro no PortAudio.

Duas formas de tocar, que se emendam sem buraco audível:

    start(params)                   -> laço da batida, NÃO bloqueante (espera)
    play_speech_over_beat(params,…) -> fala mixada sobre a batida ABAFADA

O buffer do laço é sempre um número inteiro de compassos (ver
`renderer._loop_frame_count`), então `loop=True` não desafina; e `_phase_align`
gira o buffer novo pela fase já decorrida, de modo que trocar de andamento no
meio da sessão não desloca o pulso.
"""

import logging
import time
from pathlib import Path

import numpy as np
from scipy import signal
import sounddevice as sd

from src.audio.models import DEFAULT_MOKTAK_PATH, MoktakParameters
from src.audio.renderer import AudioBuffer, render_moktak

logger = logging.getLogger(__name__)


class MoktakPlayer:
    """Mantém o relógio do compasso e toca os buffers renderizados."""

    def __init__(
        self,
        asset_path: Path = DEFAULT_MOKTAK_PATH,
        device: str | None = None,
    ) -> None:
        self.asset_path = asset_path
        self.device = device
        self._samples: AudioBuffer = np.zeros((0, 1), dtype=np.float32)
        self._beat_clock_started_at: float | None = None

    # -- Relógio do compasso ----------------------------------------------

    def _phase_align(
        self,
        samples: AudioBuffer,
        sample_rate: int,
        parameters: MoktakParameters,
        now: float,
        was_playing: bool,
    ) -> AudioBuffer:
        """Gira o buffer pela fase decorrida para a batida não 'pular'."""
        if self._beat_clock_started_at is None:
            self._beat_clock_started_at = now
            return samples
        if not was_playing:
            return samples

        beat_interval = max(1, int(round((60.0 / parameters.bpm) * sample_rate)))
        elapsed_frames = int((now - self._beat_clock_started_at) * sample_rate)
        phase_offset = elapsed_frames % beat_interval
        if not phase_offset:
            return samples
        return np.roll(samples, -phase_offset, axis=0)

    # -- Saída -------------------------------------------------------------

    def _play_samples(
        self,
        samples: AudioBuffer,
        sample_rate: int,
        *,
        blocking: bool,
        loop: bool,
    ) -> bool:
        try:
            sd.stop()
            sd.play(samples, sample_rate, device=self.device, loop=loop)
            if blocking:
                sd.wait()
            return True
        except Exception as error:  # noqa: BLE001 - som nunca derruba a interação
            logger.warning(f"Falha ao tocar o moktak: {error}")
            return False

    def start(self, parameters: MoktakParameters) -> bool:
        """Começa (ou re-afina) o laço da batida SEM bloquear."""
        now = time.monotonic()
        was_playing = bool(len(self._samples))
        samples, sample_rate = render_moktak(parameters, self.asset_path)

        if not parameters.enabled or not len(samples):
            self._beat_clock_started_at = None
            self.stop()
            return False

        samples = self._phase_align(samples, sample_rate, parameters, now, was_playing)
        self._samples = samples
        return self._play_samples(samples, sample_rate, blocking=False, loop=True)

    def play_speech_over_beat(
        self,
        parameters: MoktakParameters,
        speech_samples: AudioBuffer,
        speech_sample_rate: int,
    ) -> bool:
        """Toca a fala do Buda sobre a batida abafada (bloqueante, até o fim).

        Sem isso a batida teria de parar para o Buda falar, e a interação
        voltaria a ter os silêncios que o moktak veio preencher. `ducking_gain`
        derruba a batida para ela ficar SOB a voz, sem competir com ela.
        """
        if not len(speech_samples) or speech_sample_rate <= 0:
            return False

        now = time.monotonic()
        ducked = MoktakParameters(
            enabled=parameters.enabled,
            bpm=parameters.bpm,
            gain=parameters.gain * parameters.ducking_gain,
            intensity=parameters.intensity,
            regularity=parameters.regularity,
            duration_seconds=parameters.duration_seconds,
            ducking_gain=parameters.ducking_gain,
            fade_in_seconds=parameters.fade_in_seconds,
            fade_out_seconds=parameters.fade_out_seconds,
            frequency_scale=parameters.frequency_scale,
        )
        moktak_samples, moktak_rate = render_moktak(ducked, self.asset_path)
        if not len(moktak_samples):
            return self._play_samples(
                speech_samples, speech_sample_rate, blocking=True, loop=False
            )

        moktak_samples = self._phase_align(
            moktak_samples, moktak_rate, parameters, now, bool(len(self._samples))
        )
        speech = _resample_if_needed(speech_samples, speech_sample_rate, moktak_rate)
        speech = _match_channels(speech, moktak_samples.shape[1])

        # A fala é bem mais longa que o laço: o índice circular repõe a batida
        # por baixo dela até o fim, mantendo o pulso durante a frase inteira.
        indices = np.arange(len(speech)) % len(moktak_samples)
        mixed = np.clip(speech + moktak_samples[indices], -1.0, 1.0).astype(np.float32)

        self._samples = mixed
        return self._play_samples(mixed, moktak_rate, blocking=True, loop=False)

    def stop(self) -> None:
        """Corta o som em andamento (no-op se nada toca)."""
        self._samples = np.zeros((0, 1), dtype=np.float32)
        try:
            sd.stop()
        except Exception as error:  # noqa: BLE001
            logger.warning(f"Falha ao parar o moktak: {error}")


def _resample_if_needed(
    samples: AudioBuffer,
    source_rate: int,
    target_rate: int,
) -> AudioBuffer:
    """Reamostra a fala para a taxa do moktak (Kokoro sai em 24k, o moktak é 48k)."""
    if source_rate == target_rate:
        return samples.astype(np.float32)

    gcd = int(np.gcd(source_rate, target_rate))
    up = target_rate // gcd
    down = source_rate // gcd
    return signal.resample_poly(samples, up, down, axis=0).astype(np.float32)


def _match_channels(samples: AudioBuffer, channels: int) -> AudioBuffer:
    if samples.shape[1] == channels:
        return samples.astype(np.float32)
    if channels == 1:
        return np.mean(samples, axis=1, keepdims=True).astype(np.float32)
    if samples.shape[1] == 1:
        return np.repeat(samples, channels, axis=1).astype(np.float32)
    return samples[:, :channels].astype(np.float32)
