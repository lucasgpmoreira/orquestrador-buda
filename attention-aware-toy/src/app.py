"""Threaded webcam orchestrator for the Buddha robot.

Pipeline: attention gating (gaze) + sustained mudra detection publish an
interaction event; the event worker hands it to the `Conductor`, which runs the
whole interaction as an explicit state machine (notice → speak → listen → …),
sprinkling audible cues between phases so the pacing feels intentional.

This module owns only capture and perception (the producers) plus the on-camera
HUD. The interaction choreography lives in `src/conductor.py`; the shared state
primitives (packets, gate, board, phases) live in `src/state.py`.
"""

from queue import Empty, Full, Queue
from threading import Event, Thread
import time

import cv2
import numpy as np
from numpy.typing import NDArray

from src.attention import (
    AttentionDetector,
    AttentionState,
    GazeDurationTracker,
)
from src.conductor import Conductor
from src.clients import MudraClient, SLMClient
from src.config import (
    ATTENTION_DURATION_SECONDS,
    ATTENTION_THRESHOLD,
    CAMERA_INDEX,
    CAPTURE_HEIGHT,
    CAPTURE_MJPEG,
    CAPTURE_WIDTH,
    MUDRA_CAPTURE_HEIGHT,
    MUDRA_CAPTURE_WIDTH,
    MUDRA_CAMERA_INDEX,
    EMOTION_SAMPLE_FPS,
    EMOTION_SMOOTH_SECONDS,
    INTERACTION_COOLDOWN,
    MUDRA_API_URL,
    MUDRA_MIN_PROB,
    MUDRA_SAMPLE_FPS,
    SHOW_CAMERA_WINDOW,
    SHOW_EMOTION_SNAPSHOT_WINDOW,
    SLM_GATEWAY_URL,
)
from src.debug import draw_attention_overlay, shade_region, show_or_close
from src.emotions import EmotionDetector, EmotionSmoother
from src.startup_checks import wait_for_services
from src.state import (
    AttentionPacket,
    FramePacket,
    InteractionEvent,
    InteractionGate,
    LatestValue,
    MudraProbe,
    PHASE_IDLE,
    PHASE_LISTENING,
    PHASE_SPEAKING,
    PHASE_THINKING,
    StatusBoard,
)

CAMERA_WINDOW_NAME = "Camera"
EMOTION_SNAPSHOT_WINDOW_NAME = "Emotion Snapshot"
MUDRA_CAMERA_WINDOW_NAME = "Mudra Camera"


# =============================================================================
# Painel de estado (HUD) — mostra na janela o que o robô está fazendo agora
# =============================================================================

# Rótulo amigável + cor (BGR) por fase de exibição.
_PHASE_STYLE = {
    "WAITING": ("Aguardando alguem", (150, 150, 150)),
    "SEEING": ("Vendo voce...", (0, 200, 255)),
    PHASE_THINKING: ("Pensando...", (0, 165, 255)),
    PHASE_SPEAKING: ("Falando", (0, 220, 0)),
    PHASE_LISTENING: ("Ouvindo voce...", (255, 150, 0)),
    "COOLDOWN": ("Pausa", (120, 120, 200)),
}


def _wrap_text(text: str, width: int) -> list[str]:
    import textwrap

    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        lines.extend(textwrap.wrap(paragraph, width=width) or [""])
    return lines


def draw_status_hud(
    frame: NDArray[np.uint8],
    board: dict,
    face_present: bool,
    cooldown_left: float,
) -> None:
    """Desenha um painel no rodapé com a fase atual, o gatilho e a última fala."""
    height, width = frame.shape[:2]

    # Fase de exibição: as fases ativas vêm do Conductor; quando ocioso,
    # derivamos de cooldown/rosto para o visitante entender o que falta.
    phase = board["phase"]
    if phase in (PHASE_THINKING, PHASE_SPEAKING, PHASE_LISTENING):
        display = phase
        extra = ""
    elif cooldown_left > 0.5:
        display = "COOLDOWN"
        extra = f" ({cooldown_left:.0f}s)"
    elif face_present:
        display = "SEEING"
        extra = ""
    else:
        display = "WAITING"
        extra = ""
    label, color = _PHASE_STYLE[display]

    # Painel semi-transparente no rodapé.
    panel_h = 132
    y0 = height - panel_h
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y0), (width, height), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.rectangle(frame, (0, y0), (width, y0 + 4), color, -1)

    # Linha de estado (grande).
    trigger_txt = f"  [gatilho: {board['trigger']}]" if board["trigger"] else ""
    cv2.putText(frame, f"{label}{extra}{trigger_txt}", (12, y0 + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"#{board['interaction_count']} falas", (width - 150, y0 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # Última fala do Buda (ou o que o visitante disse), com quebra de linha.
    y = y0 + 62
    if board["visitor_said"]:
        cv2.putText(frame, f'Voce: "{board["visitor_said"][:60]}"', (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 120), 1, cv2.LINE_AA)
        y += 22
    for line in _wrap_text(board["last_speech"], width=70)[:2]:
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (230, 230, 230), 1, cv2.LINE_AA)
        y += 22


# Esqueleto da mão do MediaPipe (21 pontos): polegar, dedos e a base da palma.
_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def _draw_hand_outlines(frame: NDArray[np.uint8], probe: MudraProbe, color) -> None:
    """Desenha o esqueleto que a API de mudras viu (coordenadas normalizadas).

    Atualiza no ritmo da amostragem (MUDRA_SAMPLE_FPS), então atrasa uma fração
    de segundo em relação ao vídeo — é exatamente o que o classificador viu.
    """
    height, width = frame.shape[:2]
    s = max(1.0, width / 640.0)  # escala p/ frames grandes (a câmera de mãos é 1080p)
    lw = max(2, int(round(2 * s)))
    r = max(3, int(round(3 * s)))
    for hand in probe.hands:
        points = [(int(x * width), int(y * height)) for x, y in hand]
        for a, b in _HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], color, lw, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, r, (255, 255, 255), -1, cv2.LINE_AA)


def draw_mudra_probe(
    frame: NDArray[np.uint8],
    probe: MudraProbe | None,
    min_prob: float,
    draw_hands: bool = True,
) -> None:
    """Leitor ao vivo da detecção de mudra no canto superior DIREITO.

    O mudra NÃO é mais gatilho — é tempero anexado à fala do gaze. Este leitor só
    mostra o que a API de mãos vê agora: o esqueleto da(s) mão(s) sobre o vídeo, a
    classe top-1 com probabilidade (verde se confiante, laranja se abaixo do
    limiar) e as 2ª/3ª candidatas.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = frame.shape[1]
    # Escala tudo pelo tamanho do frame — num 1080p (câmera de mãos) o texto fixo
    # ficava minúsculo. s=1 em 640px, ~3 em 1920px.
    s = max(1.0, width / 640.0)
    bw = int(340 * s)                 # largura do bloco
    x0 = width - bw
    pad = int(8 * s)
    big, small = 0.6 * s, 0.5 * s     # tamanhos de fonte
    th = max(1, int(round(2 * s)))

    def line(text: str, y: int, scale: float, color, thickness: int) -> None:
        cv2.putText(frame, text, (x0 + pad, int(y * s)), font, scale, color, thickness, cv2.LINE_AA)

    if probe is None or probe.status == "no_hand":
        shade_region(frame, x0, int(8 * s), width - pad, int(42 * s))
        texto = "MUDRA: procurando mao..." if probe is None else "MUDRA: nenhuma mao"
        line(texto, 30, big, (150, 150, 150), th)
        return

    # status == "sampling": há uma detecção crua.
    passed = probe.probability >= min_prob
    color = (0, 220, 0) if passed else (0, 170, 255)  # verde confiante / laranja fraco
    # Em duas câmeras, o esqueleto vem da câmera de MÃOS e não bate com o vídeo
    # do rosto exibido — então só desenha quando é a própria câmera de mãos.
    if draw_hands:
        _draw_hand_outlines(frame, probe, color)

    shade_region(frame, x0, int(8 * s), width - pad, int(96 * s))
    maos = f"  ({probe.n_hands} " + ("mao)" if probe.n_hands == 1 else "maos)")
    line(f"MUDRA: {probe.label}  {probe.probability:.2f}{maos}", 30, big, color, th)
    line("(tempero da fala, nao dispara)", 56, small, (190, 190, 190), max(1, th - 1))

    if probe.topk:
        outros = "  ".join(f"{lbl} {prob:.2f}" for lbl, prob in probe.topk)
        line(f"depois: {outros}", 82, small, (200, 200, 200), max(1, th - 1))


# Cores (BGR) por valência da expressão aparente — mesma leitura que afina o moktak.
_VALENCE_COLOR = {
    "positive_expression": (90, 210, 90),   # verde
    "negative_expression": (70, 120, 255),  # laranja/vermelho
    "neutral": (180, 180, 180),             # cinza claro
}


def draw_affect_moktak_hud(frame: NDArray[np.uint8], board: dict, now: float) -> None:
    """Painel (canto superior ESQUERDO, sob a atenção): expressão aparente + moktak.

    Torna visível a cadeia afeto → ritmo: a expressão lida na última interação e o
    andamento que ela impôs à batida. O ponto pulsa no compasso (metrônomo visual
    do BPM); some quando nada está tocando.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    x0, y0 = 8, 72
    shade_region(frame, x0, y0, 330, y0 + 92)

    # --- Expressão aparente ---
    label = board["emotion_label"]
    if label:
        color = _VALENCE_COLOR.get(label, (200, 200, 200))
        curto = label.replace("_expression", "")
        texto = f"EMOCAO: {curto}  {board['emotion_confidence']:.2f}"
    else:
        color = (120, 120, 120)
        texto = "EMOCAO: --  (aguardando interacao)"
    cv2.putText(frame, texto, (x0 + 8, y0 + 26), font, 0.55, color, 2, cv2.LINE_AA)

    # --- Moktak ---
    if not board["moktak_on"]:
        cv2.putText(frame, "MOKTAK: off  (hum de espera)", (x0 + 8, y0 + 58),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        return

    playing = board["moktak_playing"]
    bpm = board["moktak_bpm"]
    gain = board["moktak_gain"]
    mok_color = (60, 180, 240) if playing else (110, 110, 110)  # âmbar quando soa
    estado = f"{bpm:.0f} BPM" if (playing and bpm > 0) else ("hum" if playing else "silencio")
    cv2.putText(frame, f"MOKTAK: {estado}", (x0 + 8, y0 + 58),
                font, 0.55, mok_color, 2, cv2.LINE_AA)

    # Barra de ganho (0..1) — o quanto a batida entra na mistura.
    bx, by, bw = x0 + 8, y0 + 70, 150
    cv2.rectangle(frame, (bx, by), (bx + bw, by + 10), (70, 70, 70), 1)
    cv2.rectangle(frame, (bx, by), (bx + int(max(0.0, min(1.0, gain)) * bw), by + 10),
                  mok_color, -1)

    # Metrônomo: o ponto pisca a cada compasso (flash no início da batida).
    if playing and bpm > 0:
        phase = (now * bpm / 60.0) % 1.0
        pulse = (1.0 - phase) ** 2  # 1.0 no ataque, decai até o próximo beat
        radius = int(5 + 7 * pulse)
        cx, cy = bx + bw + 24, by + 5
        cv2.circle(frame, (cx, cy), radius,
                   tuple(int(c * (0.35 + 0.65 * pulse)) for c in mok_color), -1, cv2.LINE_AA)


# =============================================================================
# Threads de percepção (produtores) e loop principal
# =============================================================================


def _put_latest(queue: Queue, packet) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except Empty:
            pass
    try:
        queue.put_nowait(packet)
    except Full:
        pass


def _configurar_captura(camera, width: int, height: int, rotulo: str) -> None:
    """Aplica MJPEG (se ligado) + resolução numa VideoCapture e loga o que valeu.

    MJPEG deixa a câmera comprimir o quadro → cabe muito mais no USB (crucial p/
    duas webcams na Pi). Resolução maior dá mais pixels na mão do visitante longe.
    Em câmera YUYV-only o MJPEG é ignorado sem erro; o fourcc real aparece no log.
    """
    if CAPTURE_MJPEG:
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if width and height:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    real_w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    real_h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        fourcc = int(camera.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", "replace")
    except (ValueError, OverflowError):
        fourcc = "?"
    print(f"Câmera [{rotulo}]: {real_w}x{real_h} fourcc={fourcc}")


def _mudra_camera_worker(stop_event: Event, latest_hand_frame: LatestValue) -> None:
    """2ª câmera, dedicada às MÃOS: só captura e publica o frame para o mudra.

    Leve de propósito — a detecção de mudra roda no SERVIDOR, então aqui não há
    MediaPipe; este worker só mantém `latest_hand_frame` fresco. Se a câmera de
    mudra falhar, NÃO derruba o app: o Conductor cai de volta na câmera do rosto.
    """
    camera = cv2.VideoCapture(MUDRA_CAMERA_INDEX)
    if not camera.isOpened():
        print(f"Câmera de mudra (índice {MUDRA_CAMERA_INDEX}) não abriu; "
              "mudra vai usar a câmera do rosto.")
        camera.release()
        return
    _configurar_captura(camera, MUDRA_CAPTURE_WIDTH, MUDRA_CAPTURE_HEIGHT, "mudra")
    try:
        while not stop_event.is_set():
            ok, frame = camera.read()
            if not ok:
                print("Câmera de mudra parou de entregar frame; caindo na do rosto.")
                break
            latest_hand_frame.set(FramePacket(frame=frame.copy(), timestamp=time.monotonic()))
    finally:
        camera.release()


def _camera_worker(
    stop_event: Event,
    latest_frame: LatestValue,
    attention_frames: Queue[FramePacket],
) -> None:
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print(f"Não foi possível abrir a webcam no índice {CAMERA_INDEX}.")
        stop_event.set()
        camera.release()
        return

    _configurar_captura(camera, CAPTURE_WIDTH, CAPTURE_HEIGHT, "gaze")

    try:
        while not stop_event.is_set():
            ok, frame = camera.read()
            if not ok:
                print("Não foi possível capturar um frame da webcam.")
                stop_event.set()
                break

            packet = FramePacket(frame=frame.copy(), timestamp=time.monotonic())
            latest_frame.set(packet)
            _put_latest(
                attention_frames,
                FramePacket(frame=frame.copy(), timestamp=packet.timestamp),
            )
    finally:
        camera.release()


def _attention_worker(
    stop_event: Event,
    attention_frames: Queue[FramePacket],
    latest_attention: LatestValue,
    interaction_events: Queue[InteractionEvent],
    gate: InteractionGate,
) -> None:
    gaze_tracker = GazeDurationTracker()

    try:
        with AttentionDetector() as detector:
            while not stop_event.is_set():
                try:
                    packet = attention_frames.get(timeout=0.05)
                except Empty:
                    continue

                result = detector.process(packet.frame)
                state = AttentionState.classify(
                    result.score,
                    face_detected=result.face_box is not None,
                    threshold=ATTENTION_THRESHOLD,
                )
                now = time.monotonic()
                gaze_duration = gaze_tracker.update(state, now)
                sustained_attention = (
                    state is AttentionState.ATTENDING
                    and gaze_duration >= ATTENTION_DURATION_SECONDS
                )

                latest_attention.set(
                    AttentionPacket(
                        result=result,
                        state=state,
                        gaze_duration=gaze_duration,
                    )
                )

                if sustained_attention and gate.try_acquire("gaze", now):
                    _put_latest(
                        interaction_events,
                        InteractionEvent(
                            trigger="gaze",
                            frame=packet.frame.copy(),
                            timestamp=now,
                        ),
                    )
    except Exception as error:
        print(f"Erro na thread de atenção: {error}")
        stop_event.set()


def _mudra_worker(
    stop_event: Event,
    latest_hand_frame: LatestValue,
    latest_mudra: LatestValue,
    mudra_client: MudraClient,
) -> None:
    """Amostra o mudra ao vivo — INDEPENDENTE de rosto — apenas para exibição.

    O mudra é tempero, não gatilho; a mão não depende de haver um rosto no quadro,
    então aqui só publicamos o que a API vê AGORA na câmera de mãos, a
    MUDRA_SAMPLE_FPS. (Quem usa o mudra de fato é o Conductor, na hora de falar.)
    """
    interval = 1.0 / max(MUDRA_SAMPLE_FPS, 0.1)

    try:
        while not stop_event.is_set():
            time.sleep(interval)

            frame_packet: FramePacket | None = latest_hand_frame.get()
            if frame_packet is None:
                continue  # câmera ainda não entregou frame

            detection = mudra_client.detect(frame_packet.frame)
            if detection is None:
                latest_mudra.set(MudraProbe(status="no_hand"))
                continue

            latest_mudra.set(
                MudraProbe(
                    status="sampling",
                    label=detection.label,
                    probability=detection.probability,
                    topk=tuple(
                        (item.get("label", "?"), float(item.get("probability") or 0.0))
                        for item in detection.topk[1:3]
                    ),
                    hands=tuple(tuple(map(tuple, hand)) for hand in detection.hands),
                    n_hands=detection.n_hands,
                )
            )
    except Exception as error:
        print(f"Erro na thread de mudras: {error}")
        stop_event.set()


def _emotion_worker(
    stop_event: Event,
    latest_frame: LatestValue,
    latest_emotion: LatestValue,
    board: StatusBoard,
) -> None:
    """Lê a expressão aparente CONTINUAMENTE (não só no gatilho) e a suaviza.

    Publica a leitura suavizada em `latest_emotion` — que o Conductor usa como
    tempero e o moktak segue ao vivo — e atualiza o painel de debug, que assim
    fica vivo mesmo fora de uma interação. Detector próprio (o FaceLandmarker em
    modo VIDEO não é thread-safe e exige timestamps monótonos por instância).
    """
    interval = 1.0 / max(EMOTION_SAMPLE_FPS, 0.1)
    smoother = EmotionSmoother(EMOTION_SMOOTH_SECONDS)

    try:
        with EmotionDetector() as detector:
            while not stop_event.is_set():
                inicio = time.monotonic()
                frame_packet: FramePacket | None = latest_frame.get()
                if frame_packet is not None:
                    cru = detector.detect(frame_packet.frame)
                    suave = smoother.update(cru, inicio)
                    latest_emotion.set(suave)
                    board.update(
                        emotion_label=suave.label if suave else None,
                        emotion_confidence=suave.confidence if suave else 0.0,
                    )
                # Ritmo de amostragem, descontando o tempo já gasto na inferência.
                stop_event.wait(max(0.0, interval - (time.monotonic() - inicio)))
    except Exception as error:
        print(f"Erro na thread de emoção: {error}")
        stop_event.set()


def _event_worker(
    stop_event: Event,
    interaction_events: Queue[InteractionEvent],
    latest_frame: LatestValue,
    latest_attention: LatestValue,
    latest_emotion: LatestValue,
    latest_hand_frame: LatestValue,
    latest_snapshot: LatestValue,
    gate: InteractionGate,
    board: StatusBoard,
    mudra_client: MudraClient,
    slm_client: SLMClient,
) -> None:
    """Consome eventos de gaze e delega cada interação ao Conductor.

    O worker é fino: abre/fecha o gate e devolve o board a IDLE; toda a
    coreografia (fases + cues) vive no Conductor.
    """
    try:
        conductor = Conductor(
            stop_event=stop_event,
            slm_client=slm_client,
            mudra_client=mudra_client,
            board=board,
            latest_frame=latest_frame,
            latest_attention=latest_attention,
            latest_emotion=latest_emotion,
            latest_hand_frame=latest_hand_frame,
            latest_snapshot=latest_snapshot,
        )
        while not stop_event.is_set():
            try:
                event = interaction_events.get(timeout=0.05)
            except Empty:
                continue

            gate.start()
            try:
                conductor.run_session(event)
            finally:
                board.update(phase=PHASE_IDLE, trigger=None)
                gate.release(time.monotonic())
    except Exception as error:
        print(f"Erro na thread de evento: {error}")
        stop_event.set()


def run() -> None:
    """Run the threaded webcam orchestrator loop."""
    mudra_client = MudraClient(MUDRA_API_URL)
    slm_client = SLMClient(SLM_GATEWAY_URL)
    if not wait_for_services(mudra_client, slm_client):
        return

    stop_event = Event()
    latest_frame = LatestValue()
    latest_attention = LatestValue()
    latest_emotion = LatestValue()
    latest_snapshot = LatestValue()
    latest_mudra = LatestValue()
    attention_frames: Queue[FramePacket] = Queue(maxsize=1)
    interaction_events: Queue[InteractionEvent] = Queue(maxsize=1)
    gate = InteractionGate(cooldown=INTERACTION_COOLDOWN)
    board = StatusBoard()

    # Duas câmeras? Só quando MUDRA_CAMERA_INDEX aponta para uma câmera diferente.
    # Senão, o frame das mãos É o frame do rosto (mesmo objeto) — modo 1 câmera.
    duas_cameras = MUDRA_CAMERA_INDEX >= 0 and MUDRA_CAMERA_INDEX != CAMERA_INDEX
    latest_hand_frame = LatestValue() if duas_cameras else latest_frame

    workers = [
        Thread(
            target=_camera_worker,
            args=(stop_event, latest_frame, attention_frames),
            name="camera-worker",
            daemon=True,
        ),
        Thread(
            target=_attention_worker,
            args=(stop_event, attention_frames, latest_attention, interaction_events, gate),
            name="attention-worker",
            daemon=True,
        ),
        Thread(
            target=_mudra_worker,
            args=(
                stop_event,
                latest_hand_frame,
                latest_mudra,
                mudra_client,
            ),
            name="mudra-worker",
            daemon=True,
        ),
        Thread(
            target=_emotion_worker,
            args=(stop_event, latest_frame, latest_emotion, board),
            name="emotion-worker",
            daemon=True,
        ),
        Thread(
            target=_event_worker,
            args=(
                stop_event,
                interaction_events,
                latest_frame,
                latest_attention,
                latest_emotion,
                latest_hand_frame,
                latest_snapshot,
                gate,
                board,
                mudra_client,
                slm_client,
            ),
            name="event-worker",
            daemon=True,
        ),
    ]
    if duas_cameras:
        print(f"Modo DUAS câmeras: gaze={CAMERA_INDEX}, mudra={MUDRA_CAMERA_INDEX}.")
        workers.append(
            Thread(
                target=_mudra_camera_worker,
                args=(stop_event, latest_hand_frame),
                name="mudra-camera-worker",
                daemon=True,
            )
        )

    for worker in workers:
        worker.start()

    try:
        cv2.namedWindow(CAMERA_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.namedWindow(EMOTION_SNAPSHOT_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.moveWindow(CAMERA_WINDOW_NAME, 40, 80)
        cv2.moveWindow(EMOTION_SNAPSHOT_WINDOW_NAME, 760, 80)
        if duas_cameras:
            # Preview da câmera de mãos, para você MIRAR na zona dos mudras.
            cv2.namedWindow(MUDRA_CAMERA_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.moveWindow(MUDRA_CAMERA_WINDOW_NAME, 40, 560)

        while not stop_event.is_set():
            frame_packet = latest_frame.get()
            attention_packet = latest_attention.get()
            snapshot_packet = latest_snapshot.get()

            if duas_cameras:
                hand_packet = latest_hand_frame.get()
                if hand_packet is not None:
                    # O debug do mudra (texto + esqueleto) vai AQUI, na câmera de
                    # mãos — é onde os landmarks foram detectados, então alinham.
                    hand_view = hand_packet.frame.copy()
                    draw_mudra_probe(hand_view, latest_mudra.get(), MUDRA_MIN_PROB, draw_hands=True)
                    cv2.imshow(MUDRA_CAMERA_WINDOW_NAME, hand_view)

            if frame_packet is not None:
                frame = frame_packet.frame.copy()
                face_present = False
                if attention_packet is not None:
                    draw_attention_overlay(
                        frame,
                        attention_packet.result,
                        attention_packet.state,
                        attention_packet.gaze_duration,
                    )
                    face_present = attention_packet.result.face_box is not None
                # Uma câmera: mudra na janela do rosto. Duas: o mudra tem janela
                # própria (acima), então aqui não desenha nada dele.
                if not duas_cameras:
                    draw_mudra_probe(frame, latest_mudra.get(), MUDRA_MIN_PROB)
                now = time.monotonic()
                board_snapshot = board.snapshot()
                draw_affect_moktak_hud(frame, board_snapshot, now)
                draw_status_hud(
                    frame,
                    board_snapshot,
                    face_present=face_present,
                    cooldown_left=gate.cooldown_remaining(now),
                )
                show_or_close(CAMERA_WINDOW_NAME, SHOW_CAMERA_WINDOW, frame)

            if snapshot_packet is not None:
                show_or_close(
                    EMOTION_SNAPSHOT_WINDOW_NAME,
                    SHOW_EMOTION_SNAPSHOT_WINDOW,
                    snapshot_packet.frame,
                )

            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                stop_event.set()
                break

            time.sleep(0.001)
    finally:
        stop_event.set()
        for worker in workers:
            worker.join(timeout=2.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
