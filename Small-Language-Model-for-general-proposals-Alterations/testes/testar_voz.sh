#!/bin/bash
# =============================================================================
# testes/testar_voz.sh — Teste do Pipeline de Voz (STT -> LLM/RAG -> TTS)
# =============================================================================
# Verifica os três serviços de voz e o gateway, usando a pasta audios/ do
# projeto como local dos áudios:
#
#   - Entrada: usa audios/pergunta.wav se existir (SEU áudio); senão, gera
#     audios/teste.wav com o próprio TTS.
#   - Saída:   salva a resposta falada do gateway em audios/resposta.wav.
#
# Pré-requisitos:
#   - Serviços no ar: NOME_MODELO=<modelo> docker compose up gateway
#     (o gateway sobe stt, tts e servidor por depends_on)
#   - curl instalado
#
# Uso:
#   bash testes/testar_voz.sh
#   bash testes/testar_voz.sh 9001 9002 8080      # portas STT TTS GATEWAY
#   AUDIO=/caminho/fala.mp3 bash testes/testar_voz.sh   # usa um áudio específico
#   IDIOMA=pt bash testes/testar_voz.sh           # idioma do áudio (padrão: en)
# =============================================================================

PORTA_STT=${1:-9001}
PORTA_TTS=${2:-9002}
PORTA_GATEWAY=${3:-8080}

URL_STT="http://localhost:${PORTA_STT}"
URL_TTS="http://localhost:${PORTA_TTS}"
URL_GATEWAY="http://localhost:${PORTA_GATEWAY}"

IDIOMA=${IDIOMA:-en}

# Raiz do projeto (este script fica em testes/), independente do diretório atual.
RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
AUDIO_DIR="${RAIZ}/audios"
mkdir -p "${AUDIO_DIR}"

ENTRADA="${AUDIO:-}"                       # áudio de entrada (env AUDIO tem prioridade)
GERADO="${AUDIO_DIR}/teste.wav"            # gerado pelo TTS quando não há entrada própria
RESPOSTA="${AUDIO_DIR}/resposta.wav"       # resposta falada do gateway

VERDE='\033[0;32m'; VERMELHO='\033[0;31m'; AMARELO='\033[1;33m'; SEM_COR='\033[0m'
PASSOU=0; FALHOU=0

testar() {
    local nome="$1"; local comando="$2"; local esperado="$3"
    echo -n "  Testando: ${nome}... "
    resposta=$(eval "$comando" 2>&1)
    if echo "$resposta" | grep -q "$esperado"; then
        echo -e "${VERDE}PASSOU${SEM_COR}"; PASSOU=$((PASSOU + 1))
    else
        echo -e "${VERMELHO}FALHOU${SEM_COR}"
        echo "    Esperado conter: '${esperado}'"
        echo "    Recebido: $(echo "$resposta" | head -c 200)"
        FALHOU=$((FALHOU + 1))
    fi
}

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║       Pipeline de Voz — Testes (STT/TTS/Gateway)     ║"
echo "╚══════════════════════════════════════════════════════╝"
echo "  Pasta de áudios: ${AUDIO_DIR}"

echo ""
echo "--- Saúde dos serviços ---"
testar "GET ${URL_STT}/saude" "curl -s '${URL_STT}/saude'" '"status":"ok"'
testar "GET ${URL_TTS}/saude" "curl -s '${URL_TTS}/saude'" '"status":"ok"'
testar "GET ${URL_GATEWAY}/saude" "curl -s '${URL_GATEWAY}/saude'" '"status"'

# ---------------------------------------------------------------------------
# Define o áudio de entrada: prioridade audios/pergunta.wav > env AUDIO > gerar
# ---------------------------------------------------------------------------
echo ""
echo "--- Preparando áudio de entrada ---"
if [ -z "${ENTRADA}" ] && [ -s "${AUDIO_DIR}/pergunta.wav" ]; then
    ENTRADA="${AUDIO_DIR}/pergunta.wav"
fi

if [ -n "${ENTRADA}" ]; then
    if [ -s "${ENTRADA}" ]; then
        echo -e "  ${VERDE}Usando seu áudio:${SEM_COR} ${ENTRADA}"
    else
        echo -e "  ${VERMELHO}Áudio informado não existe:${SEM_COR} ${ENTRADA}"
        ENTRADA=""
    fi
fi

if [ -z "${ENTRADA}" ]; then
    echo "  Nenhum áudio próprio encontrado — gerando um com o TTS em ${GERADO}"
    testar \
        "POST ${URL_TTS}/falar gera WAV" \
        "curl -s -o '${GERADO}' -w '%{content_type}' -X POST '${URL_TTS}/falar' \
            -H 'Content-Type: application/json' \
            -d '{\"texto\": \"What does Nirvana mean?\"}'" \
        "audio/wav"
    [ -s "${GERADO}" ] && ENTRADA="${GERADO}"
fi

echo ""
echo "--- STT: transcrever o áudio de entrada ---"
if [ -s "${ENTRADA}" ]; then
    testar \
        "POST ${URL_STT}/transcrever devolve texto" \
        "curl -s -X POST '${URL_STT}/transcrever' -F 'audio=@${ENTRADA}' -F 'idioma=${IDIOMA}'" \
        '"texto"'
else
    echo -e "  ${AMARELO}Pulado: não há áudio de entrada.${SEM_COR}"
fi

echo ""
echo "--- Gateway: pipeline completo (áudio -> resposta falada) ---"
if [ -s "${ENTRADA}" ]; then
    # Salva a resposta falada (decodificada do base64) em audios/resposta.wav.
    testar \
        "POST ${URL_GATEWAY}/conversar retorna transcrição + resposta + áudio" \
        "curl -s -X POST '${URL_GATEWAY}/conversar' \
            -F 'audio=@${ENTRADA}' -F 'idioma=${IDIOMA}' -F 'modo=rag' \
            -o '${AUDIO_DIR}/.resposta.json' -w '%{http_code}' && grep -q audio_base64 '${AUDIO_DIR}/.resposta.json' && echo audio_base64" \
        'audio_base64'

    if [ -s "${AUDIO_DIR}/.resposta.json" ] && command -v python3 >/dev/null 2>&1; then
        python3 - "$AUDIO_DIR/.resposta.json" "$RESPOSTA" <<'PY' 2>/dev/null && echo -e "  ${VERDE}Resposta falada salva em:${SEM_COR} ${RESPOSTA}"
import sys, json, base64
entrada, saida = sys.argv[1], sys.argv[2]
with open(entrada) as f:
    dados = json.load(f)
with open(saida, "wb") as f:
    f.write(base64.b64decode(dados["audio_base64"]))
print("Transcrição :", dados.get("transcricao", ""))
print("Resposta    :", dados.get("resposta", "")[:160])
print("Tempos      :", dados.get("tempos", {}))
PY
    fi
    rm -f "${AUDIO_DIR}/.resposta.json"
else
    echo -e "  ${AMARELO}Pulado: não há áudio de entrada.${SEM_COR}"
fi

TOTAL=$((PASSOU + FALHOU))
echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║                   RESULTADO DOS TESTES               ║"
echo "╚══════════════════════════════════════════════════════╝"
echo -e "  Passaram : ${VERDE}${PASSOU}/${TOTAL}${SEM_COR}"
[ $FALHOU -gt 0 ] && echo -e "  Falharam : ${VERMELHO}${FALHOU}/${TOTAL}${SEM_COR}"
echo ""

if [ -s "${RESPOSTA}" ]; then
    echo -e "${AMARELO}Ouça a resposta gerada:${SEM_COR}"
    echo "  aplay '${RESPOSTA}'    # ou abra o arquivo no seu player"
    echo ""
fi

if [ $PASSOU -gt 0 ]; then
    echo -e "${AMARELO}Exemplo de uso do pipeline de voz:${SEM_COR}"
    echo ""
    echo "  curl -X POST ${URL_GATEWAY}/conversar \\"
    echo "    -F 'audio=@audios/pergunta.wav' -F 'idioma=${IDIOMA}' -F 'modo=rag' \\"
    echo "    | jq -r .audio_base64 | base64 -d > audios/resposta.wav"
    echo ""
fi

[ $FALHOU -eq 0 ]
