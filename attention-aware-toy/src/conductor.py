"""Conductor — orquestra UMA interação como máquina de estados explícita.

Antes, toda a coreografia (pensar → falar → ouvir → repetir → encerrar) vivia
num único `while` aninhado dentro do `_event_worker`, o que a tornava rígida e
difícil de acompanhar. Aqui cada fase é um método com transição explícita, e
entre as fases tocam-se *earcons* (cues) que preenchem os silêncios e dão ritmo:

    NOTICED ──▶ SPEAK ──▶ LISTEN ──▶ (SPEAK ⇄ LISTEN)* ──▶ CLOSE ──▶ END
       │                    │
       │ 🔔 notado           │ 🔔 sua vez / 🔔 captei / 🔔 não entendi
       └────────────────────┘

Sob tudo isso corre o MOKTAK (목탁): a batida de madeira começa assim que o Buda
nota o visitante e só cala em dois momentos — quando é a vez do visitante falar
(senão a batida vaza no microfone) e no encerramento. Durante a fala do Buda ela
não para: é MIXADA abafada sob a voz (`play_speech_over_beat`), para a sessão
inteira ter um pulso contínuo em vez de blocos de silêncio. O andamento vem da
expressão aparente do visitante (`audio.policy.decide_moktak`): mais lento em
expressão negativa, mais espaçoso ainda se houver um mudra de calma, mais vivo
em expressão positiva.

A expressão é lida CONTINUAMENTE (thread `_emotion_worker`, suavizada) — não num
único instante — então, durante as esperas de reflexão, a batida SEGUE AO VIVO a
expressão que muda (`_adapting_beat` re-afina quando a banda de andamento troca).
Na fala o mix é fixo (o andamento do início da frase) e na escuta há silêncio.

O ÚNICO gatilho é o olhar (gaze). O mudra e a expressão aparente não disparam
nada: são sinais de contexto ("tempero") anexados ao pedido, e o servidor os
tece na resposta via Ollama. Assim a experiência tem uma só porta de entrada.
"""

import logging
import time
from contextlib import contextmanager
from threading import Event, Thread

import requests

from src.audio import (
    MoktakPlayer,
    cues,
    decide_moktak,
    decode_wav_bytes,
    play_cue,
    play_wav_bytes,
    record_utterance,
)
from src.clients import MudraDetection, SLMClient
from src.config import (
    AUDIO_DEVICE,
    AUDIO_ENABLED,
    FACE_ABSENCE_GRACE_SECONDS,
    INTERACTION_COOLDOWN,
    MOKTAK_ADAPT_INTERVAL,
    MOKTAK_ENABLED,
    MOKTAK_GAIN,
    SERVOS_ENABLED,
    TTS_SPEED,
    TTS_VOICE,
)
from src.robot import ServoController
from src.debug import draw_emotion_overlay
from src.emotions import EmotionState
from src.state import (
    AttentionPacket,
    EmotionSnapshot,
    FramePacket,
    InteractionEvent,
    LatestValue,
    PHASE_LISTENING,
    PHASE_SPEAKING,
    PHASE_THINKING,
    StatusBoard,
)

logger = logging.getLogger(__name__)

# Estados da máquina.
_NOTICED = "NOTICED"
_SPEAK = "SPEAK"
_LISTEN = "LISTEN"
_CLOSE = "CLOSE"
_END = "END"


class Conductor:
    """Roda a máquina de estados de uma sessão de interação por vez.

    É criado uma única vez (mantém `interaction_count` entre sessões) e o
    event worker chama `run_session(event)` a cada gatilho. O gate e o
    board são de fora: o worker abre/fecha o gate, o Conductor cuida das fases.
    """

    def __init__(
        self,
        *,
        stop_event,
        slm_client: SLMClient,
        mudra_client,
        board: StatusBoard,
        latest_frame: LatestValue,
        latest_attention: LatestValue,
        latest_emotion: LatestValue,
        latest_hand_frame: LatestValue,
        latest_snapshot: LatestValue,
    ) -> None:
        self._stop = stop_event
        self._slm = slm_client
        self._mudra_client = mudra_client
        # Expressão aparente lida CONTINUAMENTE por uma thread dedicada (suavizada);
        # o Conductor apenas consome a última leitura, em vez de detectar por fase.
        self._latest_emotion = latest_emotion
        # Frame para o detector de mudra: câmera das MÃOS (= câmera do rosto no
        # modo de uma câmera). Separa o campo largo do gaze do campo apertado da mão.
        self._latest_hand_frame = latest_hand_frame
        self._board = board
        self._latest_frame = latest_frame
        self._latest_attention = latest_attention
        self._latest_snapshot = latest_snapshot
        self.interaction_count = 0

        # O player é criado UMA vez: ele guarda o relógio do compasso, então
        # recriá-lo por sessão faria a batida recomeçar fora de fase.
        self._moktak = (
            MoktakPlayer(device=AUDIO_DEVICE) if AUDIO_ENABLED and MOKTAK_ENABLED else None
        )
        self._board.update(moktak_on=self._moktak is not None)

        # Corpo do robô (servos). Criado UMA vez; degrada pra no-op sem hardware.
        # Sobe/desce numa thread própria, então disparar um gesto não bloqueia a fala.
        self._servos = ServoController(stop_event, enabled=SERVOS_ENABLED)

        # Estado por sessão (reiniciado em run_session).
        self._history: list[dict] = []
        self._reply = None
        self._trigger = "gaze"
        self._event: InteractionEvent | None = None
        self._beat = None

    # -- API pública -------------------------------------------------------

    def run_session(self, event: InteractionEvent) -> None:
        """Executa uma interação completa, do gatilho ao encerramento."""
        self._history = []
        self._reply = None
        self._trigger = event.trigger
        self._event = event
        # Mudra "pegajoso" da sessão: o último gesto realmente visto. Deixa uma
        # pergunta sobre o gesto ser ancorada mesmo se a mão já baixou ao falar.
        self._session_mudra = None
        # Andamento corrente do moktak; recalculado a cada leitura de expressão.
        self._beat = None

        handlers = {
            _NOTICED: self._phase_noticed,
            _SPEAK: self._phase_speak,
            _LISTEN: self._phase_listen,
            _CLOSE: self._phase_close,
        }
        phase = _NOTICED
        while phase != _END and not self._stop.is_set():
            phase = handlers[phase]()

        # Fim da sessão (por qualquer caminho, inclusive aborto): o corpo volta
        # ao repouso, para não ficar virado/inclinado entre visitantes.
        self._servos.rest()

    # -- Fases -------------------------------------------------------------

    def _phase_noticed(self) -> str:
        """Gaze recém-disparado: avisa que notou e prepara a primeira fala.

        O mudra (se houver) e a expressão aparente entram como TEMPERO do contexto:
        o gatilho é sempre o olhar; o servidor tece esses sinais na reflexão.
        """
        event = self._event
        play_cue(cues.NOTICED)  # 🔔 "eu te vejo" — imediato
        self._servos.perform("greet")  # 🤖 vira o corpo pro visitante (não bloqueia)
        self._board.update(phase=PHASE_THINKING, trigger=event.trigger, visitor_said="")

        # 🪵 A batida entra cobrindo a detecção one-shot do mudra e o /interagir
        # (rede + LLM + TTS) — senão, após o "eu te vejo", ficaria silêncio na espera.
        # Já começa no andamento que a expressão ao vivo pede.
        emotion = self._latest_emotion.get()
        self._start_beat(emotion)
        mudra = self._mudra_client.detect(self._mudra_frame(event.frame))  # one-shot
        self._session_mudra = mudra  # abre a sessão (Abhaya, etc.)

        tempero = (f" +mudra({mudra.label})" if mudra else "")
        expr = emotion.label.replace("_expression", "") if emotion else "?"
        print(f"\n▶ Interação #{self.interaction_count} — gaze{tempero} | expressão: {expr}")

        # Enquanto o servidor pensa, a batida SEGUE a expressão ao vivo (o thread
        # principal fica bloqueado no HTTP, então quem re-afina é o adaptador).
        try:
            with self._adapting_beat():
                context = self._context(event.trigger, self._latest_emotion.get(), mudra)
                self._reply = self._slm.interact(context)
        except requests.RequestException as error:
            print(f"  ✗ SLM indisponível ({error}); interação abortada.")
            self._stop_beat()
            return _END

        # A batida NÃO é cortada aqui: segue tocando e é mixada sob a fala no
        # _phase_speak, para a passagem espera → fala não ter buraco de silêncio.
        self._history = [{"role": "buddha", "text": self._reply.text}]
        self._publish_snapshot(event.frame, self._latest_emotion.get())
        return _SPEAK

    def _phase_speak(self) -> str:
        """Fala a resposta atual (self._reply) e passa a ouvir."""
        reply = self._reply
        self.interaction_count += 1
        print(f"  🗣  Buda [{reply.source}]: {reply.text}")
        self._board.update(
            phase=PHASE_SPEAKING,
            last_speech=reply.text,
            interaction_count=self.interaction_count,
        )
        self._speak_audio(reply.audio_wav)
        return _LISTEN

    def _phase_listen(self) -> str:
        """Ouve o visitante. Um mudra mostrado agora vira tempero da resposta de voz."""
        if not self._face_present():
            return _CLOSE

        self._board.update(phase=PHASE_LISTENING, trigger=None, visitor_said="")
        # 🪵 Silêncio para o visitante: a batida vazaria no microfone e o STT a
        # transcreveria como ruído. O turno dele é o único trecho sem pulso.
        self._stop_beat()
        play_cue(cues.YOUR_TURN)  # 🔔 "pode falar"
        print("  👂 ouvindo...")
        utterance = record_utterance()
        if utterance is None:
            print("  (silêncio — encerrando a conversa)")
            return _CLOSE

        play_cue(cues.GOT_IT)  # 🔔 "captei"
        self._board.update(phase=PHASE_THINKING, trigger="voice")

        # 🪵 A batida volta enquanto sobe o áudio, o servidor processa
        # (STT+LLM+TTS) e a resposta desce — cobre qualquer latência de rede e
        # emenda direto na fala, que a mixa abafada por baixo.
        hand_packet: FramePacket | None = self._latest_hand_frame.get()
        # Detecta o mudra mostrado AGORA (na câmera das mãos) e o envia no contexto:
        # sem isso, uma pergunta dêitica ("what is this mudra?") não tem como ser
        # ancorada e o RAG casa o texto por acaso (respondeu Namaskar vendo Abhaya).
        mudra_now = self._mudra_client.detect(hand_packet.frame) if hand_packet else None
        # A mão pode ter baixado ao falar (ou a pergunta é sobre o mudra feito
        # ANTES). Se nada é detectado agora, ancora no gesto que abriu a interação
        # — senão "what was that mudra I made before?" casa por acaso (respondeu
        # Namaskar tendo sido Abhaya).
        if mudra_now:
            self._session_mudra = mudra_now
        mudra_ref = mudra_now or self._session_mudra
        self._start_beat(self._latest_emotion.get())
        try:
            with self._adapting_beat():  # a batida segue a expressão ao vivo na espera
                voice_context = self._context("voice", self._latest_emotion.get(), mudra_ref)
                voice_context.pop("tts", None)
                reply = self._slm.converse(
                    utterance, voice_context, voice=TTS_VOICE, speed=TTS_SPEED
                )
        except requests.HTTPError as error:
            if getattr(error.response, "status_code", None) == 422:
                print("  (não entendi a fala — ouvindo de novo)")
                play_cue(cues.DIDNT_GET)  # 🔔 "não entendi"
                return _LISTEN
            print(f"  ✗ erro no /conversar ({error}); encerrando a conversa.")
            return _CLOSE
        except requests.RequestException as error:
            print(f"  ✗ gateway indisponível ({error}); encerrando a conversa.")
            return _CLOSE

        # Como no _phase_noticed, a batida segue viva até ser mixada sob a fala.
        print(f"  🧑 Você: {reply.transcription}")
        if reply.transcription:
            self._history.append({"role": "visitor", "text": reply.transcription})
        self._history.append({"role": "buddha", "text": reply.text})
        self._reply = reply
        self._board.update(visitor_said=reply.transcription or "")
        return _SPEAK

    def _phase_close(self) -> str:
        """Encerra a sessão com uma despedida audível."""
        self._stop_beat()  # 🪵 o pulso morre antes da despedida
        self._servos.perform("farewell")  # 🤖 leve reverência (o rest() vem no fim da sessão)
        play_cue(cues.FAREWELL)  # 🔔 "vá em paz"
        print(f"■ fim da interação (pausa de {INTERACTION_COOLDOWN:.0f}s)\n")
        return _END

    # -- Auxiliares --------------------------------------------------------

    def _context(
        self,
        trigger: str,
        emotion: EmotionState | None,
        mudra: MudraDetection | None,
    ) -> dict:
        """Monta o payload de contexto (mesmo contrato do gateway /interagir)."""
        attention: AttentionPacket | None = self._latest_attention.get()
        return {
            "trigger": trigger,
            "attention_state": attention.state.name if attention else None,
            "gaze_duration": round(attention.gaze_duration, 2) if attention else 0.0,
            "emotion": (
                {"label": emotion.label, "confidence": round(emotion.confidence, 3)}
                if emotion
                else None
            ),
            "mudra": (
                {"label": mudra.label, "probability": round(mudra.probability, 3)}
                if mudra
                else None
            ),
            "interaction_count": self.interaction_count,
            "session_id": "exhibit",
            "historico": self._history[-6:] or None,
            "tts": {"enabled": AUDIO_ENABLED, "voz": TTS_VOICE, "velocidade": TTS_SPEED},
        }

    # -- Moktak ------------------------------------------------------------

    def _decide_beat(self, emotion: EmotionState | None):
        """Traduz a expressão/mudra/atenção de agora em parâmetros de batida."""
        attention: AttentionPacket | None = self._latest_attention.get()
        return decide_moktak(
            emotion,
            self._session_mudra,
            attention_state=attention.state if attention else None,
            base_gain=MOKTAK_GAIN,
        )

    def _start_beat(self, emotion: EmotionState | None = None) -> None:
        """(Re)começa a batida no andamento que a expressão de agora pede.

        Chamável a qualquer momento: o player alinha a fase, então re-afinar no
        meio da espera muda o andamento sem o pulso 'pular'. Sem moktak, cai no
        hum "hmm..." dos earcons, que era o preenchimento anterior. A expressão
        exibida no painel vem da thread de emoção contínua, não daqui.
        """
        if self._moktak is None:
            cues.start_cue(cues.THINKING, loop=True)
            self._board.update(moktak_playing=True, moktak_bpm=0.0, moktak_gain=0.0)
            return

        self._beat = self._decide_beat(emotion)
        self._moktak.start(self._beat)
        self._board.update(
            moktak_playing=self._beat.enabled,
            moktak_bpm=self._beat.bpm,
            moktak_gain=self._beat.gain,
        )

    def _stop_beat(self) -> None:
        """Cala a batida (ou o hum, se o moktak está desligado)."""
        self._board.update(moktak_playing=False)
        if self._moktak is None:
            cues.stop_cue()
            return
        self._moktak.stop()

    @contextmanager
    def _adapting_beat(self):
        """Enquanto o bloco roda (uma espera de rede bloqueante), uma thread segue
        a expressão AO VIVO e re-afina a batida quando a banda de andamento muda.

        Confina toda a concorrência de áudio à janela da espera: só o adaptador
        toca o device aqui (o thread principal está preso no HTTP). Ao sair, o
        adaptador é encerrado ANTES de a fala/os cues assumirem o device.
        """
        if self._moktak is None:  # o hum não tem andamento a seguir
            yield
            return

        stop = Event()
        thread = Thread(target=self._adapt_beat_loop, args=(stop,), daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=1.0)

    def _adapt_beat_loop(self, stop: Event) -> None:
        """Re-afina a batida pela emoção suavizada até `stop`; só re-renderiza
        quando o andamento/ganho realmente muda (histerese via bandas discretas)."""
        while not stop.wait(MOKTAK_ADAPT_INTERVAL):
            novo = self._decide_beat(self._latest_emotion.get())
            atual = self._beat
            if atual is not None and (
                novo.bpm == atual.bpm
                and novo.gain == atual.gain
                and novo.enabled == atual.enabled
            ):
                continue  # nada mudou — não reinicia o laço à toa
            self._beat = novo
            self._moktak.start(novo)  # phase-aligned: troca de andamento sem pulo
            self._board.update(
                moktak_playing=novo.enabled,
                moktak_bpm=novo.bpm,
                moktak_gain=novo.gain,
            )

    def _publish_snapshot(self, frame, emotion: EmotionState | None) -> None:
        snapshot = frame.copy()
        draw_emotion_overlay(snapshot, emotion)
        self._latest_snapshot.set(EmotionSnapshot(frame=snapshot, emotion=emotion))

    def _mudra_frame(self, fallback):
        """Frame para o detector de mudra: o mais recente da câmera das mãos, ou
        o `fallback` (frame do gatilho) se a câmera de mãos ainda não publicou /
        falhou. No modo de uma câmera, a de mãos É a do rosto."""
        hand = self._latest_hand_frame.get()
        return hand.frame if hand is not None else fallback

    def _face_present(self) -> bool:
        """True se há rosto AGORA, ou se ele reaparece dentro da janela de
        tolerância. Assim um desvio curto do olhar (ou uma piscada da detecção)
        NÃO encerra a conversa — só uma ausência sustentada por
        FACE_ABSENCE_GRACE_SECONDS. Quando há rosto, retorna na hora (sem espera);
        só paga a espera quando o rosto sumiu, aguardando ele voltar.
        """
        deadline = time.monotonic() + FACE_ABSENCE_GRACE_SECONDS
        while not self._stop.is_set():
            attention: AttentionPacket | None = self._latest_attention.get()
            if attention is not None and attention.result.face_box is not None:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
        return False

    def _speak_audio(self, reply_audio: bytes | None) -> None:
        """Fala a resposta — sobre a batida abafada, quando há moktak tocando."""
        if not reply_audio or not AUDIO_ENABLED:
            return

        if self._moktak is None or self._beat is None or not self._beat.enabled:
            self._stop_beat()  # sem mixagem, o preenchimento cala para a voz entrar
            play_wav_bytes(reply_audio, blocking=True, device=AUDIO_DEVICE)
            return

        fala, taxa = decode_wav_bytes(reply_audio)
        self._moktak.play_speech_over_beat(self._beat, fala, taxa)
