#!/usr/bin/env python3
"""raspberry.py — bootstrap do LADO CLIENTE do robô do Buda.

Sobe, em ordem e de forma supervisionada:

  1. o TÚNEL SSH (autossh) que traz as portas do servidor GPU para localhost;
  2. o ORQUESTRADOR (`python -m src.app`) — webcam, mic, som, percepção e voz.

Feito para rodar sozinho num kiosk/Raspberry: espera o túnel ficar de pé antes
de subir o app, reinicia o app se ele cair, e derruba tudo limpo no Ctrl-C /
desligamento. Usa só a biblioteca padrão — roda com o `python3` do sistema.

AUTENTICAÇÃO (leia o cabeçalho do README/DEPLOY):
  Por padrão usa CHAVE SSH (SRV_AUTH=key). Rode `ssh-copy-id $SRV` UMA vez e o
  túnel reconecta sozinho para sempre, sem senha — essencial num evento onde a
  rede oscila. O modo senha (SRV_AUTH=password) existe como muleta, mas o
  sshpass+autossh não realimenta a senha ao reconectar; evite no evento.

Tudo é configurável por variável de ambiente (ver bloco CONFIG abaixo).
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def _carregar_env_file() -> None:
    """Carrega raspberry.env (ao lado deste arquivo) para o ambiente, se existir.

    É o ÚNICO lugar de configuração do cliente: em vez de digitar variáveis a
    cada vez (e às vezes esquecer, deixando os defaults valerem), edite o
    raspberry.env. Usa setdefault, então uma variável passada inline AINDA
    sobrescreve o arquivo. O mesmo arquivo serve de EnvironmentFile no systemd.
    """
    env_path = Path(__file__).resolve().parent / "raspberry.env"
    if not env_path.is_file():
        return
    for linha in env_path.read_text().splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, _, valor = linha.partition("=")
        os.environ.setdefault(chave.strip(), valor.strip().strip('"').strip("'"))


_carregar_env_file()  # ANTES de ler qualquer os.environ abaixo

# ---------------------------------------------------------------------------
# CONFIG (tudo overridável por env — nada de segredo escrito aqui dentro)
# ---------------------------------------------------------------------------

SRV = os.environ.get("SRV", "sirc4120@100.110.173.12")

# Portas encaminhadas do servidor para localhost. O orquestrador fala com
# localhost:8001 (mudra-api) e localhost:8080 (gateway) — os defaults do app já
# apontam para cá. Adicione 8500 em EXTRA_PORTS se quiser sondar o SLM direto.
PORTAS = [8001, 8080]
EXTRA_PORTS = [int(p) for p in os.environ.get("EXTRA_PORTS", "").split(",") if p.strip()]

# key = chave SSH (recomendado); password = sshpass (frágil na reconexão).
SRV_AUTH = os.environ.get("SRV_AUTH", "key").strip().lower()
# No modo password, a senha vem de SRV_PASS (env) ou de um arquivo protegido
# (chmod 600). NUNCA fica hardcoded neste .py.
SRV_PASS = os.environ.get("SRV_PASS")
SRV_PASS_FILE = Path(os.environ.get("SRV_PASS_FILE", Path.home() / ".config/buda/srv_pass"))

# Câmera: no pop-os do Lucas é 1 (índice 0 é device de metadata). Num Raspberry
# costuma ser 0 — ajuste CAMERA_INDEX no ambiente do Pi.
CAMERA_INDEX = os.environ.get("CAMERA_INDEX", "1")
# Se o CAMERA_INDEX pedido não entregar frame, escolhe sozinho o primeiro que
# entrega (robusto a índice que muda entre reboots). Desligue com =0 para exigir
# exatamente o índice pedido.
CAMERA_AUTODETECT = os.environ.get("CAMERA_AUTODETECT", "1").strip().lower() in ("1", "true", "yes", "on")

# Quanto esperar o túnel abrir as portas antes de desistir.
TUNEL_TIMEOUT_S = float(os.environ.get("TUNEL_TIMEOUT_S", "40"))
# Espera entre tentativas de religar o app se ele cair.
APP_RESTART_BACKOFF_S = float(os.environ.get("APP_RESTART_BACKOFF_S", "3"))
# Se o app viver MENOS que isso, conta como "falha rápida" (não subiu de verdade:
# câmera/mic/serviço). Acima disso, foi um encerramento normal e o contador zera.
MIN_HEALTHY_UPTIME_S = float(os.environ.get("MIN_HEALTHY_UPTIME_S", "15"))
# Depois de N falhas rápidas seguidas, PARA de religar e diagnostica — em vez de
# martelar pra sempre (era o loop que você viu com a câmera fora).
MAX_FAST_FAILS = int(os.environ.get("MAX_FAST_FAILS", "3"))
# DRY_RUN=1 só imprime os comandos e sai — útil para conferir antes de valer.
DRY_RUN = os.environ.get("DRY_RUN", "").strip().lower() in ("1", "true", "yes", "on")

# Caminhos derivados da localização deste arquivo (portável para o Pi).
AQUI = Path(__file__).resolve().parent          # .../attention-aware-toy
VENV_PY = AQUI / ".venv" / "bin" / "python"      # python do venv do cliente (default)
# Override do interpretador que roda o app: útil na Raspberry, onde o venv pode
# estar em outro caminho (ou você quer usar um python do sistema com as deps).
APP_PYTHON = os.environ.get("APP_PYTHON")

_encerrando = False  # vira True nos handlers de sinal


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[raspberry {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def porta_aberta(porta: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    """True se dá pra conectar em host:porta (o túnel já está encaminhando)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, porta)) == 0


def montar_comando_tunel() -> list[str]:
    """Monta o comando do autossh (com sshpass na frente, se modo senha)."""
    todas_portas = PORTAS + EXTRA_PORTS
    encaminhamentos: list[str] = []
    for porta in todas_portas:
        encaminhamentos += ["-L", f"{porta}:localhost:{porta}"]

    autossh = [
        "autossh",
        "-M", "0",  # sem porta de monitor; confiamos no ServerAlive do ssh
        "-N",       # sem comando remoto: só encaminhar portas
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-o", "ExitOnForwardFailure=yes",   # se o -L falhar, ssh sai e autossh retenta
        "-o", "StrictHostKeyChecking=accept-new",  # 1a conexão num Pi novo não trava
        *encaminhamentos,
        SRV,
    ]

    if SRV_AUTH == "password":
        senha_file = _preparar_arquivo_senha()
        return ["sshpass", "-f", str(senha_file), *autossh]
    return autossh


def _preparar_arquivo_senha() -> Path:
    """Garante um arquivo de senha (chmod 600) para o sshpass, sem inline no .py."""
    if not shutil.which("sshpass"):
        _fatal(
            "SRV_AUTH=password exige o sshpass, que não está instalado.\n"
            "  Instale:  sudo apt install sshpass\n"
            "  OU (recomendado) use chave:  ssh-copy-id $SRV  e deixe SRV_AUTH=key"
        )
    if SRV_PASS:  # veio por env → grava num arquivo temporário protegido
        SRV_PASS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SRV_PASS_FILE.write_text(SRV_PASS + "\n")
        SRV_PASS_FILE.chmod(0o600)
    if not SRV_PASS_FILE.is_file():
        _fatal(
            "Modo senha sem senha disponível. Faça UMA das opções:\n"
            f"  echo 'SUA_SENHA' > {SRV_PASS_FILE} && chmod 600 {SRV_PASS_FILE}\n"
            "  ou exporte SRV_PASS=... antes de rodar.\n"
            "  (Melhor ainda: use chave SSH — ssh-copy-id $SRV — e SRV_AUTH=key.)"
        )
    SRV_PASS_FILE.chmod(0o600)
    log("AVISO: modo senha (sshpass) não realimenta a senha ao reconectar; "
        "para o evento, prefira chave SSH.")
    return SRV_PASS_FILE


def python_do_app() -> str:
    """Resolve o interpretador que roda o app: APP_PYTHON > venv local > erro."""
    if APP_PYTHON:
        if not Path(APP_PYTHON).is_file():
            _fatal(f"APP_PYTHON={APP_PYTHON} não existe.")
        return APP_PYTHON
    if VENV_PY.is_file():
        return str(VENV_PY)
    _fatal(
        f"venv do cliente não encontrado em {VENV_PY}.\n"
        "  O venv é POR MÁQUINA — o do PC não serve na Raspberry (aponta pro\n"
        "  miniconda x86). Crie um venv NATIVO aqui na Pi:\n"
        f"    cd {AQUI}\n"
        "    python3 -m venv .venv\n"
        "    .venv/bin/pip install -r requirements.robot.txt\n"
        "  Ou aponte um interpretador pronto:  APP_PYTHON=/caminho/python python3 raspberry.py\n"
        "  (Aviso: mediapipe/opencv em ARM pode exigir wheels específicas — veja as notas.)"
    )


def montar_comando_app() -> tuple[list[str], dict]:
    """Comando do orquestrador + ambiente com os defaults do kiosk."""
    env = os.environ.copy()
    env.setdefault("CAMERA_INDEX", CAMERA_INDEX)
    return [python_do_app(), "-m", "src.app"], env


def _fatal(msg: str) -> None:
    log("ERRO: " + msg)
    sys.exit(1)


# Probe roda no python do VENV (que tem o cv2); assim o raspberry.py continua
# stdlib-only e o teste reflete EXATAMENTE o que o app vai enxergar (mesmo
# usuário/sessão → mesmas permissões de /dev/video*).
_PROBE_SRC = (
    "import cv2\n"
    "oks=[]\n"
    "for i in range(6):\n"
    "    c=cv2.VideoCapture(i)\n"
    "    f=False\n"
    "    if c.isOpened():\n"
    "        r,fr=c.read(); f=bool(r and fr is not None)\n"
    "    c.release()\n"
    "    if f: oks.append(i)\n"
    "print('OKS:'+','.join(map(str,oks)))\n"
)


def _probe_cameras() -> list[int] | None:
    """Índices 0..5 que ENTREGAM frame (não só abrem). None se o probe nem rodou."""
    try:
        res = subprocess.run(
            [python_do_app(), "-c", _PROBE_SRC],
            cwd=str(AQUI), capture_output=True, text=True, timeout=40,
        )
    except Exception as error:  # noqa: BLE001
        log(f"probe de câmera não rodou ({error}); seguindo sem checar.")
        return None
    for linha in res.stdout.splitlines():
        if linha.startswith("OKS:"):
            corpo = linha[4:].strip()
            return [int(x) for x in corpo.split(",") if x.strip()] if corpo else []
    return None


def _preflight_camera(env: dict) -> None:
    """Confere a câmera antes de subir o app; autodetecta ou aborta com diagnóstico."""
    working = _probe_cameras()
    if working is None:
        return  # não deu pra checar — deixa o app tentar

    pedido = env.get("CAMERA_INDEX", CAMERA_INDEX)
    log(f"câmeras que entregam frame: {working or 'NENHUMA'} (pedido: CAMERA_INDEX={pedido})")

    try:
        pedido_i = int(pedido)
    except (TypeError, ValueError):
        pedido_i = None

    if pedido_i in working:
        return  # o índice pedido funciona

    if not working:
        _fatal(
            "nenhuma câmera entrega frame para este usuário/sessão.\n"
            "  - webcam conectada e livre (não em uso por outro app)?\n"
            "  - PERMISSÃO: o usuário está no grupo 'video'? Um kiosk/systemd NÃO\n"
            "    herda o ACL do desktop gráfico, então precisa do grupo:\n"
            "        sudo usermod -aG video,audio $USER   (depois relogar/reiniciar)"
        )

    if CAMERA_AUTODETECT:
        escolhido = working[0]
        env["CAMERA_INDEX"] = str(escolhido)
        log(f"CAMERA_INDEX={pedido} não entrega frame; autodetect escolheu {escolhido}.")
    else:
        _fatal(
            f"CAMERA_INDEX={pedido} não entrega frame. Índices válidos agora: {working}.\n"
            f"  Rode:  CAMERA_INDEX={working[0]} python3 raspberry.py\n"
            "  (ou deixe CAMERA_AUTODETECT=1 para escolher sozinho)"
        )


# ---------------------------------------------------------------------------
# Ciclo de vida dos processos filhos
# ---------------------------------------------------------------------------

def iniciar(cmd: list[str], **kwargs) -> subprocess.Popen:
    """Sobe um filho em sessão própria (para poder matar o grupo inteiro)."""
    return subprocess.Popen(cmd, start_new_session=True, **kwargs)


def encerrar(proc: subprocess.Popen | None, nome: str) -> None:
    """Derruba um filho e todo o grupo dele, com SIGTERM e depois SIGKILL."""
    if proc is None or proc.poll() is not None:
        return
    log(f"encerrando {nome}...")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        log(f"{nome} não saiu; SIGKILL.")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def esperar_tunel() -> bool:
    """Espera TODAS as portas ficarem alcançáveis (ou estoura o timeout)."""
    alvo = PORTAS + EXTRA_PORTS
    prazo = time.monotonic() + TUNEL_TIMEOUT_S
    log(f"esperando o túnel abrir as portas {alvo} (até {TUNEL_TIMEOUT_S:.0f}s)...")
    while time.monotonic() < prazo and not _encerrando:
        if all(porta_aberta(p) for p in alvo):
            log("túnel de pé: todas as portas respondem.")
            return True
        time.sleep(1.0)
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    global _encerrando

    tunel: subprocess.Popen | None = None
    app: subprocess.Popen | None = None

    def _sinal(signum, _frame):
        global _encerrando
        _encerrando = True
        log(f"sinal {signal.Signals(signum).name} recebido — desligando.")

    signal.signal(signal.SIGINT, _sinal)
    signal.signal(signal.SIGTERM, _sinal)

    cmd_tunel = montar_comando_tunel()
    cmd_app, env_app = montar_comando_app()

    # Máscara o caminho do arquivo de senha no log, nada de vazar o conteúdo.
    log(f"servidor: {SRV}  | auth: {SRV_AUTH}  | portas: {PORTAS + EXTRA_PORTS}")
    log("túnel: " + " ".join(cmd_tunel))
    log(f"app:   {' '.join(cmd_app)}  (CAMERA_INDEX={env_app.get('CAMERA_INDEX')})")

    if DRY_RUN:
        log("DRY_RUN: nada foi iniciado.")
        return 0

    if not shutil.which("autossh"):
        _fatal("autossh não encontrado. Instale:  sudo apt install autossh")

    try:
        # 1) Túnel — mas se as portas JÁ estão abertas, um túnel já está de pé
        #    (execução anterior ou autossh manual). Subir outro só daria "Address
        #    already in use" e o autossh morreria. Então REUTILIZA o existente.
        alvo = PORTAS + EXTRA_PORTS
        if all(porta_aberta(p) for p in alvo):
            log(f"portas {alvo} já abertas — um túnel já está de pé; REUTILIZANDO.")
            log("  (quer um túnel novo? mate o antigo antes:  pkill -f autossh )")
            tunel = None
        else:
            log("subindo o túnel SSH...")
            tunel = iniciar(cmd_tunel)
            if not esperar_tunel():
                if _encerrando:
                    return 0
                _fatal(
                    "o túnel não abriu as portas a tempo.\n"
                    "  - modo chave? rode antes:  ssh-copy-id " + SRV + "\n"
                    "  - servidor no ar e Tailscale conectado? (tailscale status)\n"
                    "  - as portas 8001/8080 estão de pé no servidor?\n"
                    "  - túnel velho preso? mate com:  pkill -f autossh"
                )

        # 1.5) Pré-voo de câmera: falha rápido e claro se não há câmera acessível,
        #      ou autodetecta o índice certo (evita o crash-loop confuso).
        _preflight_camera(env_app)

        # 2) Orquestrador — supervisionado com guarda anti-loop: religa se cair,
        #    mas desiste (com diagnóstico) se falhar rápido várias vezes seguidas.
        falhas_rapidas = 0
        while not _encerrando:
            log("subindo o orquestrador (python -m src.app)...")
            inicio_app = time.monotonic()
            app = iniciar(cmd_app, cwd=str(AQUI), env=env_app)

            # Enquanto o app roda, vigia também o túnel; se o autossh morrer de vez
            # (raro, ele mesmo se recupera), derruba tudo pra religar do zero.
            codigo = None
            while not _encerrando:
                try:
                    codigo = app.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    # Só vigia o túnel se NÓS o subimos (reutilizado = tunel None).
                    if tunel is not None and tunel.poll() is not None:
                        log("o autossh morreu; encerrando para religar tudo.")
                        _encerrando = True
                    continue
                break

            if _encerrando:
                break

            uptime = time.monotonic() - inicio_app
            if uptime < MIN_HEALTHY_UPTIME_S:
                falhas_rapidas += 1
                log(f"o orquestrador caiu em {uptime:.0f}s (código {codigo}) — "
                    f"falha rápida {falhas_rapidas}/{MAX_FAST_FAILS} (não subiu de verdade).")
            else:
                falhas_rapidas = 0
                log(f"o orquestrador saiu (código {codigo}) após {uptime:.0f}s.")

            if falhas_rapidas >= MAX_FAST_FAILS:
                _fatal(
                    "o orquestrador não fica de pé (falhou rápido várias vezes seguidas).\n"
                    "  Causa mais provável = CÂMERA:\n"
                    "    - índice errado? descubra o certo e rode:  CAMERA_INDEX=N python3 raspberry.py\n"
                    "    - sem permissão? kiosk/systemd NÃO herda o ACL do desktop; ponha o\n"
                    "      usuário nos grupos de dispositivo:  sudo usermod -aG video,audio $USER\n"
                    "      (saia e entre na sessão, ou reinicie, para valer)\n"
                    "  Pode ser também mic/som ou serviço fora do ar — veja o log acima."
                )

            espera = APP_RESTART_BACKOFF_S * max(1, falhas_rapidas)
            log(f"religando o app em {espera:.0f}s...")
            time.sleep(espera)

        return 0
    finally:
        encerrar(app, "orquestrador")
        encerrar(tunel, "túnel")
        log("tudo encerrado.")


if __name__ == "__main__":
    sys.exit(main())
