"""Runtime configuration for the Buddha robot orchestrator (env vars with defaults)."""

import os


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


# --- Camera / attention gating (moved from app.py) ---
CAMERA_INDEX = _env_int("CAMERA_INDEX", 0)
# Resolução de captura. 0 = usa o padrão da webcam (~640x480). Subir dá mais
# pixels na mão do visitante longe (ajuda o detector de mudra), ao custo de mais
# CPU na atenção/emoção. Ex.: CAPTURE_WIDTH=1280 CAPTURE_HEIGHT=720
CAPTURE_WIDTH = _env_int("CAPTURE_WIDTH", 0)
CAPTURE_HEIGHT = _env_int("CAPTURE_HEIGHT", 0)
# Força MJPEG na captura (a câmera comprime o quadro) — essencial p/ duas webcams
# USB caberem na banda da Pi. Só surte efeito se a câmera suportar; em YUYV-only
# é no-op (o formato real é logado). 0 desliga.
CAPTURE_MJPEG = _env_bool("CAPTURE_MJPEG", True)

# --- 2ª câmera dedicada ao mudra (mãos) ---
# O olho do robô pede campo LARGO (rosto de longe); a mão pede campo APERTADO
# (mão grande no quadro). Uma 2ª webcam enquadrando a zona das mãos resolve essa
# tensão. -1 = usa a MESMA câmera do gaze (modo de uma câmera, comportamento atual).
# A detecção de mudra passa a usar esta câmera; atenção/emoção seguem na do rosto.
MUDRA_CAMERA_INDEX = _env_int("MUDRA_CAMERA_INDEX", -1)
MUDRA_CAPTURE_WIDTH = _env_int("MUDRA_CAPTURE_WIDTH", 0)
MUDRA_CAPTURE_HEIGHT = _env_int("MUDRA_CAPTURE_HEIGHT", 0)
# Score MÍNIMO (0..1) para o estado virar ATTENDING (o gatilho de gaze). MENOR =
# MENOS sensível/exigente, dispara mais fácil. Calibre no local vendo o score no
# painel: ATTENTION_THRESHOLD=0.6 python -m src.app
ATTENTION_THRESHOLD = _env_float("ATTENTION_THRESHOLD", 0.7)
# O olho do robô fica ABAIXO da câmera, então olhar "reto pro olho" inclina a
# cabeça um pouco pra baixo — o que o detector penalizaria como desvio. Este
# offset (GRAUS) desloca o pitch "ideal" para baixo, fazendo esse olhar contar
# como atenção. CALIBRE no local: veja o pitch no painel enquanto alguém olha o
# olho e ponha esse valor aqui (o sinal depende do modelo; teste + e -).
GAZE_PITCH_OFFSET_DEG = _env_float("GAZE_PITCH_OFFSET_DEG", 0.0)
# Tolerância do pitch (graus) em torno do ideal. MAIOR = MENOS sensível a
# inclinação vertical da cabeça.
GAZE_PITCH_TOLERANCE_DEG = _env_float("GAZE_PITCH_TOLERANCE_DEG", 22.0)
# Quanto tempo de olhar sustentado dispara a interação. Maior = olhar mais
# deliberado (a pessoa realmente parou diante da obra), menos disparo por relance.
# O rastreador tolera piscadas/jitter, então esse tempo é de atenção "real".
# Calibre no local: ATTENTION_DURATION_SECONDS=3 python -m src.app
ATTENTION_DURATION_SECONDS = _env_float("ATTENTION_DURATION_SECONDS", 2.5)

# --- Debug windows ---
SHOW_CAMERA_WINDOW = _env_bool("SHOW_CAMERA_WINDOW", True)
SHOW_EMOTION_SNAPSHOT_WINDOW = _env_bool("SHOW_EMOTION_SNAPSHOT_WINDOW", True)

# --- External services ---
MUDRA_API_URL = os.environ.get("MUDRA_API_URL", "http://localhost:8001")
SLM_GATEWAY_URL = os.environ.get("SLM_GATEWAY_URL", "http://localhost:8080")

# --- Mudra (NÃO é gatilho: é tempero da fala do gaze) ---
# Só afeta o leitor ao vivo na câmera. FPS de amostragem do painel e limiar de
# probabilidade para colorir a leitura (verde confiante / laranja fraco).
MUDRA_SAMPLE_FPS = _env_float("MUDRA_SAMPLE_FPS", 2.0)
MUDRA_MIN_PROB = _env_float("MUDRA_MIN_PROB", 0.6)

# --- Interaction gating (o gaze é o único gatilho) ---
INTERACTION_COOLDOWN = _env_float("INTERACTION_COOLDOWN", 15.0)
# DURANTE a conversa, quanto tempo o rosto pode sumir sem encerrar. O visitante
# não precisa encarar o tempo todo — um desvio curto (ou uma piscada da detecção)
# não deve terminar a experiência. Só uma ausência sustentada além disso encerra.
FACE_ABSENCE_GRACE_SECONDS = _env_float("FACE_ABSENCE_GRACE_SECONDS", 4.0)

# --- Audio output / voice conversation ---
AUDIO_ENABLED = _env_bool("AUDIO_ENABLED", True)
AUDIO_DEVICE = os.environ.get("AUDIO_DEVICE") or None
MIC_DEVICE = os.environ.get("MIC_DEVICE") or None
MIC_SAMPLE_RATE = _env_int("MIC_SAMPLE_RATE", 16000)
LISTEN_WINDOW_SECONDS = _env_float("LISTEN_WINDOW_SECONDS", 6.0)
UTTERANCE_MAX_SECONDS = _env_float("UTTERANCE_MAX_SECONDS", 10.0)
UTTERANCE_SILENCE_SECONDS = _env_float("UTTERANCE_SILENCE_SECONDS", 1.2)
VAD_ENERGY_THRESHOLD = _env_float("VAD_ENERGY_THRESHOLD", 0.01)

# --- Expressão aparente (leitura contínua) ---
# A emoção é amostrada o TEMPO TODO numa thread própria (não só no gatilho), para
# o moktak seguir a expressão que muda e o painel ficar ao vivo. FPS baixo basta
# (é tempero, não gatilho) e poupa CPU. A janela de suavização estabiliza o
# rótulo para o andamento não pular a cada frame.
EMOTION_SAMPLE_FPS = _env_float("EMOTION_SAMPLE_FPS", 5.0)
EMOTION_SMOOTH_SECONDS = _env_float("EMOTION_SMOOTH_SECONDS", 1.2)

# --- Servos (corpo do robô) ---
# Move a estátua (cabeça/tronco/braços) nas fases da interação. Tenta ligar por
# padrão; se não houver hardware/servo_config (ex.: no pop-os), degrada pra no-op
# sozinho. Ponha 0 para forçar desligado mesmo na Pi.
SERVOS_ENABLED = _env_bool("SERVOS_ENABLED", True)

# --- Moktak (목탁) ---
# A batida de madeira que dá pulso à sessão: cobre as esperas e segue ABAFADA
# sob a fala do Buda. Desligue (MOKTAK_ENABLED=0) para voltar ao hum "hmm..."
# dos earcons — útil se o som da sala já for cheio ou o PortAudio reclamar.
MOKTAK_ENABLED = _env_bool("MOKTAK_ENABLED", True)
# Volume da batida (0..1) antes do abafamento. Calibre no local: a batida deve
# ficar sob a voz, não competir com ela.
MOKTAK_GAIN = _env_float("MOKTAK_GAIN", 0.40)
# Com que frequência a batida re-consulta a expressão ao vivo durante as esperas
# de reflexão. Só re-afina de fato quando a banda de andamento muda (histerese).
MOKTAK_ADAPT_INTERVAL = _env_float("MOKTAK_ADAPT_INTERVAL", 0.3)

# --- TTS ---
# Voz Kokoro. am_* = masculina americana (combina com o Buda); af_* = feminina.
# Ex.: am_michael (calma), am_onyx (grave), am_fenrir, bm_george (britânica).
TTS_VOICE = os.environ.get("TTS_VOICE", "am_michael")
# Velocidade da fala (1.0 = normal). Abaixo de 1 deixa a fala mais lenta e
# contemplativa — combina com a persona e disfarça a latência dos modelos
# maiores. O gateway ainda reduz mais 10% em expressão aparente negativa.
TTS_SPEED = _env_float("TTS_SPEED", 0.88)
