"""End-to-end integration test without the webcam.

Feeds a static image through the real pipeline pieces (mudra API + emotion
detector + SLM gateway) with a synthetic context, then plays or saves the WAV.

    python scripts/test_integration.py --image mudra.jpg
    python scripts/test_integration.py --image mudra.jpg --trigger gaze --no-audio
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2

from src.clients import MudraClient, SLMClient
from src.config import AUDIO_ENABLED, MUDRA_API_URL, SLM_GATEWAY_URL, TTS_VOICE
from src.emotions import EmotionDetector


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Foto estática (ex.: um mudra).")
    parser.add_argument("--trigger", choices=("gaze", "mudra"), default="mudra")
    parser.add_argument("--no-audio", action="store_true", help="Não toca o WAV (dry-run).")
    parser.add_argument("--save-wav", default=None, help="Salva o WAV neste caminho.")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Não foi possível ler a imagem: {args.image}")
        return 1

    mudra_client = MudraClient(MUDRA_API_URL)
    slm_client = SLMClient(SLM_GATEWAY_URL)
    print(f"mudra-api ok={mudra_client.health()}  slm-gateway ok={slm_client.health()}")

    print("Detectando mudra...")
    mudra = mudra_client.detect(frame)
    print(f"  mudra={mudra}")

    print("Detectando expressão aparente...")
    with EmotionDetector() as detector:
        emotion = detector.detect(frame)
    print(f"  emotion={emotion.label if emotion else None}")

    context = {
        "trigger": args.trigger,
        "attention_state": "ATTENDING",
        "gaze_duration": 2.5,
        "emotion": (
            {"label": emotion.label, "confidence": emotion.confidence} if emotion else None
        ),
        "mudra": (
            {"label": mudra.label, "probability": mudra.probability} if mudra else None
        ),
        "interaction_count": 0,
        "session_id": "test",
        "tts": {"enabled": not args.no_audio or bool(args.save_wav), "voz": TTS_VOICE},
    }

    print(f"Chamando /interagir (trigger={args.trigger})...")
    start = time.time()
    reply = slm_client.interact(context)
    print(f"  [{reply.source}] em {time.time() - start:.1f}s: {reply.text}")

    if reply.audio_wav:
        if args.save_wav:
            Path(args.save_wav).write_bytes(reply.audio_wav)
            print(f"WAV salvo em {args.save_wav}")
        if not args.no_audio and AUDIO_ENABLED:
            from src.audio import play_wav_bytes

            print("Tocando resposta...")
            play_wav_bytes(reply.audio_wav)
    else:
        print("Sem áudio na resposta (TTS desativado ou indisponível).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
