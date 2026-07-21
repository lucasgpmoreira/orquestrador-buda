"""Speaker playback of in-memory WAV bytes.

Uses sounddevice (PortAudio) + the stdlib wave module — no files on disk.
If PortAudio misbehaves on the exhibition host, the documented fallback is
piping the bytes to `aplay` (see INTEGRATION.md).
"""

import io
import logging
import wave

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

_DTYPES = {1: np.int8, 2: np.int16, 4: np.int32}


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decodifica WAV em memória para float32 normalizado, sempre 2-D (n, canais).

    O moktak precisa MIXAR a fala com a batida, e mixar exige as amostras em
    ponto flutuante na mesma escala. Concentrar a decodificação aqui evita que
    o caminho com batida e o caminho seco divirjam no formato.
    """
    with wave.open(io.BytesIO(data), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        dtype = _DTYPES.get(wav.getsampwidth())
        frames = wav.readframes(wav.getnframes())

    if dtype is None:
        raise ValueError("Formato WAV não suportado (sample width inesperado).")

    samples = np.frombuffer(frames, dtype=dtype).reshape(-1, channels)

    info = np.iinfo(dtype)
    escala = float(max(abs(info.min), info.max))
    return (samples.astype(np.float32) / escala), sample_rate


def play_wav_bytes(data: bytes, blocking: bool = True, device: str | None = None) -> None:
    """Plays WAV bytes on the default (or named) output device."""
    samples, sample_rate = decode_wav_bytes(data)

    sd.play(samples, samplerate=sample_rate, device=device)
    if blocking:
        sd.wait()
