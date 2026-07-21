"""Mic recording with a simple energy-based VAD.

record_utterance() waits for speech to start (up to `listen_window` seconds),
records until sustained silence (or `max_seconds`), and returns the utterance
as 16-bit mono WAV bytes — ready to upload to the gateway's /conversar.
Returns None if nobody spoke during the listen window.
"""

import io
import logging
import wave

import numpy as np
import sounddevice as sd

from src.config import (
    MIC_DEVICE,
    MIC_SAMPLE_RATE,
    LISTEN_WINDOW_SECONDS,
    UTTERANCE_MAX_SECONDS,
    UTTERANCE_SILENCE_SECONDS,
    VAD_ENERGY_THRESHOLD,
)

logger = logging.getLogger(__name__)

_BLOCK_SECONDS = 0.1


def _rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(block.astype(np.float64)))))


def record_utterance(
    listen_window: float = LISTEN_WINDOW_SECONDS,
    max_seconds: float = UTTERANCE_MAX_SECONDS,
    silence_seconds: float = UTTERANCE_SILENCE_SECONDS,
    energy_threshold: float = VAD_ENERGY_THRESHOLD,
    sample_rate: int = MIC_SAMPLE_RATE,
    device: str | None = MIC_DEVICE,
) -> bytes | None:
    """Records one utterance from the mic; None if no speech in the window."""
    block_frames = int(sample_rate * _BLOCK_SECONDS)
    blocks: list[np.ndarray] = []
    speech_started = False
    waited = 0.0
    recorded = 0.0
    silent = 0.0

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_frames,
            device=device,
        ) as stream:
            while True:
                block, _ = stream.read(block_frames)
                block = block[:, 0]
                loud = _rms(block) >= energy_threshold

                if not speech_started:
                    waited += _BLOCK_SECONDS
                    if loud:
                        speech_started = True
                        blocks.append(block)
                    elif waited >= listen_window:
                        return None
                    continue

                blocks.append(block)
                recorded += _BLOCK_SECONDS
                silent = 0.0 if loud else silent + _BLOCK_SECONDS
                if silent >= silence_seconds or recorded >= max_seconds:
                    break
    except sd.PortAudioError as error:
        logger.error(f"Erro no microfone: {error}")
        return None

    audio = np.concatenate(blocks)
    pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm16.tobytes())
    return buffer.getvalue()
