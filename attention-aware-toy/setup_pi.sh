#!/usr/bin/env bash
# =============================================================================
# setup_pi.sh — prepara o CLIENTE (orquestrador) numa Raspberry Pi aarch64.
# =============================================================================
# Roda UMA vez na Pi (após `git pull`). Deixa tudo pronto para `python3 raspberry.py`.
#
# O problema que ele resolve: a Pi vem com Python 3.13, e a mediapipe NÃO tem
# wheel para 3.13 (só até cp312). Em vez de mexer no Python do sistema, este
# script instala um Python 3.12 isolado via `uv` (baixa um CPython pronto, não
# compila nada) e monta o .venv com ele — que o raspberry.py acha sozinho.
#
# Requisitos: Raspberry Pi OS 64-bit (aarch64) e internet.
# =============================================================================
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$DIR/requirements.pi.txt"
VENV="$DIR/.venv"
PYVER="3.12"

log() { printf '\n\033[1;36m[setup_pi]\033[0m %s\n' "$*"; }
die() { printf '\n\033[1;31m[setup_pi] ERRO:\033[0m %s\n' "$*" >&2; exit 1; }

# --- 0. Sanidade -------------------------------------------------------------
ARCH="$(uname -m)"
log "arquitetura: $ARCH"
[ "$ARCH" = "aarch64" ] || die "esta Pi não é aarch64 (é '$ARCH').
  A mediapipe só tem wheel para aarch64. Se for armv7l, reinstale o
  Raspberry Pi OS 64-bit antes de continuar."
[ -f "$REQ" ] || die "não achei $REQ (rodou do diretório errado? deve estar em attention-aware-toy/)."

# --- 1. Bibliotecas de sistema ----------------------------------------------
# libportaudio2 -> sounddevice (mic/alto-falantes) | libopenblas0 -> numpy/scipy
# libgl1 + libglib2.0-0 -> import do opencv (cv2) | curl -> baixar o uv
log "instalando libs de sistema (precisa de sudo)..."
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  libportaudio2 libopenblas0 libgl1 libglib2.0-0 curl ca-certificates

# --- 2. uv (gerenciador de Python/pacotes) ----------------------------------
if ! command -v uv >/dev/null 2>&1; then
  log "instalando o uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
# o instalador põe o uv em ~/.local/bin; garante no PATH desta sessão
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || die "uv não ficou no PATH. Abra um novo terminal e rode o script de novo."
log "uv: $(uv --version)"

# --- 3. Python 3.12 isolado --------------------------------------------------
log "baixando um CPython $PYVER isolado (não toca no Python do sistema)..."
uv python install "$PYVER"

# --- 4. venv + dependências --------------------------------------------------
log "criando o venv em $VENV com Python $PYVER..."
uv venv --python "$PYVER" "$VENV"

log "instalando as dependências (mediapipe, opencv, sounddevice, scipy...)..."
uv pip install --python "$VENV/bin/python" -U pip
uv pip install --python "$VENV/bin/python" -r "$REQ"

# --- 5. Grupos de dispositivo (câmera + som) --------------------------------
# Kiosk/systemd NÃO herda o ACL do desktop gráfico; sem estes grupos o app não
# abre /dev/video* nem o áudio.
NEED_RELOGIN=0
for grp in video audio; do
  if ! id -nG "$USER" | tr ' ' '\n' | grep -qx "$grp"; then
    log "adicionando $USER ao grupo '$grp'..."
    sudo usermod -aG "$grp" "$USER"
    NEED_RELOGIN=1
  fi
done

# --- 6. Prova rápida ---------------------------------------------------------
log "conferindo os imports principais no venv..."
"$VENV/bin/python" - <<'PY'
import mediapipe, cv2, numpy, scipy, sounddevice, requests
print("  mediapipe", mediapipe.__version__)
print("  opencv   ", cv2.__version__)
print("  numpy    ", numpy.__version__, "| scipy", scipy.__version__)
print("  sounddevice OK | requests OK")
PY

log "PRONTO. O raspberry.py acha esse .venv sozinho."
echo   "   Rode:  cd $DIR && python3 raspberry.py"
echo   "   (câmera na Pi costuma ser índice 0: CAMERA_INDEX=0 python3 raspberry.py — mas o autodetect resolve)"
if [ "$NEED_RELOGIN" = "1" ]; then
  printf '\n\033[1;33m[setup_pi] ATENÇÃO:\033[0m você foi adicionado a grupos (video/audio).\n'
  echo   "   FAÇA LOGOUT/LOGIN (ou reinicie) antes de rodar, senão a câmera/áudio não abrem."
fi
