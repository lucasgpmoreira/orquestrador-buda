#!/bin/bash
# =============================================================================
# testes/testar_interagir.sh — Bateria de testes do fluxo do robô do Buda
# =============================================================================
# Exercita o /interagir (servidor e gateway) com os contextos que o robô
# envia na mostra: os 10 mudras, gatilho de olhar com cada emoção, variação
# (anti-repetição), latência e áudio do gateway.
#
# Pré-requisitos:
#   - Serviços de pé: docker compose up -d gateway
#   - Ollama rodando no host com o modelo baixado (senão tudo cai em fallback)
#
# Uso:
#   bash testes/testar_interagir.sh
#   PORTA=8500 PORTA_GATEWAY=8080 bash testes/testar_interagir.sh
# =============================================================================

# --- Configurações ---
PORTA=${PORTA:-8500}
PORTA_GATEWAY=${PORTA_GATEWAY:-8080}
URL_SERVIDOR="http://localhost:${PORTA}"
URL_GATEWAY="http://localhost:${PORTA_GATEWAY}"
PASSOU=0
FALHOU=0

# --- Cores para saída colorida ---
VERDE='\033[0;32m'
VERMELHO='\033[0;31m'
AMARELO='\033[1;33m'
SEM_COR='\033[0m'

# =============================================================================
# Funções auxiliares
# =============================================================================

ok()   { echo -e "  ${VERDE}PASS${SEM_COR} $1"; PASSOU=$((PASSOU+1)); }
falha(){ echo -e "  ${VERMELHO}FAIL${SEM_COR} $1"; FALHOU=$((FALHOU+1)); }
secao(){ echo; echo -e "${AMARELO}== $1 ==${SEM_COR}"; }

# interagir <json> -> imprime "fonte|texto" (ou vazio em erro)
interagir() {
    curl -s -m 60 -X POST "${URL_SERVIDOR}/interagir" \
        -H 'Content-Type: application/json' -d "$1" \
        | python3 -c "import json,sys
try:
    d = json.load(sys.stdin)
    print(d.get('fonte','') + '|' + d.get('texto','').replace('|',' '))
except Exception:
    pass"
}

# =============================================================================
# 1. Saúde
# =============================================================================
secao "1. Saúde do servidor (${URL_SERVIDOR})"

SAUDE=$(curl -s -m 10 "${URL_SERVIDOR}/saude")
echo "  $SAUDE"
echo "$SAUDE" | grep -q '"rag_ativo":true'    && ok "RAG ativo"    || falha "RAG inativo"
echo "$SAUDE" | grep -q '"ollama_ativo":true' && ok "Ollama ativo" || falha "Ollama inativo (tudo cairá em rag_verbatim!)"

# =============================================================================
# 2. Os 10 mudras (espera fonte=rag+ollama e texto não vazio)
# =============================================================================
secao "2. Gatilho de mudra — as 10 classes"

MUDRAS="Abhaya Dharmachakra Dhyana Hakini Karana Namaskar Uttarabodhi Vajra Vajrapradama Vitarka"
for M in $MUDRAS; do
    R=$(interagir "{\"trigger\":\"mudra\",\"mudra\":{\"label\":\"$M\",\"probability\":0.9},\"emotion\":{\"label\":\"neutral_expression\",\"confidence\":0.5}}")
    FONTE="${R%%|*}"; TEXTO="${R#*|}"
    if [ "$FONTE" = "rag+ollama" ] && [ -n "$TEXTO" ]; then
        ok "$M: $(echo "$TEXTO" | cut -c1-70)..."
    elif [ -n "$TEXTO" ]; then
        falha "$M respondeu, mas fonte=$FONTE (esperado rag+ollama)"
    else
        falha "$M: sem resposta"
    fi
done

# =============================================================================
# 3. Gatilho de olhar (gaze) com as 3 expressões
# =============================================================================
secao "3. Gatilho de olhar — 3 expressões aparentes"

for E in positive_expression negative_expression neutral_expression; do
    R=$(interagir "{\"trigger\":\"gaze\",\"attention_state\":\"ATTENDING\",\"gaze_duration\":2.0,\"emotion\":{\"label\":\"$E\",\"confidence\":0.8}}")
    FONTE="${R%%|*}"; TEXTO="${R#*|}"
    [ -n "$TEXTO" ] && ok "$E [$FONTE]: $(echo "$TEXTO" | cut -c1-60)..." \
                    || falha "$E: sem resposta"
done

# =============================================================================
# 4. Anti-repetição (3x o mesmo mudra deve variar o texto)
# =============================================================================
secao "4. Variação — 3 chamadas idênticas (Dhyana)"

CORPO='{"trigger":"mudra","mudra":{"label":"Dhyana","probability":0.9},"emotion":{"label":"positive_expression","confidence":0.8}}'
R1=$(interagir "$CORPO"); R2=$(interagir "$CORPO"); R3=$(interagir "$CORPO")
DISTINTAS=$(printf '%s\n%s\n%s\n' "${R1#*|}" "${R2#*|}" "${R3#*|}" | sort -u | grep -c .)
if [ "$DISTINTAS" -ge 3 ]; then
    ok "3 respostas distintas"
elif [ "$DISTINTAS" -ge 2 ]; then
    ok "2 de 3 distintas (aceitável)"
else
    falha "as 3 respostas foram iguais (reescrita não está variando)"
fi

# =============================================================================
# 5. Latência (modelo quente; a mostra precisa de resposta rápida)
# =============================================================================
secao "5. Latência de uma chamada quente"

T0=$(date +%s.%N)
interagir "$CORPO" > /dev/null
T1=$(date +%s.%N)
LAT=$(echo "$T1 $T0" | awk '{printf "%.1f", $1-$2}')
if awk "BEGIN{exit !($LAT < 5)}"; then
    ok "${LAT}s (< 5s)"
else
    falha "${LAT}s (>= 5s — modelo frio? GPU ocupada?)"
fi

# =============================================================================
# 6. Gateway com TTS (texto + áudio WAV)
# =============================================================================
secao "6. Gateway ${URL_GATEWAY}/interagir (com áudio)"

WAV=/tmp/teste_interagir.wav
RESP=$(curl -s -m 120 -X POST "${URL_GATEWAY}/interagir" -H 'Content-Type: application/json' \
    -d '{"trigger":"mudra","mudra":{"label":"Vitarka","probability":0.9},"emotion":{"label":"negative_expression","confidence":0.7},"tts":{"enabled":true}}')
if [ -z "$RESP" ]; then
    falha "gateway não respondeu em ${URL_GATEWAY} (porta fechada? túnel sem -L ${PORTA_GATEWAY}? serviço caído?)"
elif ! echo "$RESP" | python3 -c "import json,sys; json.load(sys.stdin)" 2>/dev/null; then
    falha "gateway respondeu algo que não é JSON: $(echo "$RESP" | head -c 200)"
else
echo "$RESP" | python3 -c "import json,sys,base64
d = json.load(sys.stdin)
audio = d.get('audio_base64')
open('${WAV}','wb').write(base64.b64decode(audio)) if audio else None
print(f\"  texto: {d.get('texto','')[:70]}...\")
print(f\"  fonte={d.get('fonte')} tempos={d.get('tempos')}\")
sys.exit(0 if audio else 1)"
if [ $? -eq 0 ]; then
    ok "áudio recebido -> ${WAV} ($(stat -c%s ${WAV} 2>/dev/null || echo '?') bytes) — ouça com: aplay ${WAV}"
else
    falha "gateway não retornou áudio (veja docker compose logs tts)"
fi
fi

# =============================================================================
# 7. Fallback (informativo — requer derrubar o Ollama manualmente)
# =============================================================================
secao "7. Fallback (manual)"
echo "  Para testar a cascata de fallbacks, pare o Ollama e rode de novo:"
echo "    sudo systemctl stop ollama && bash testes/testar_interagir.sh"
echo "  Esperado: seção 2 responde com fonte=rag_verbatim (nunca sem resposta)."
echo "  Depois: sudo systemctl start ollama"

# =============================================================================
# Resumo
# =============================================================================
echo
echo -e "${AMARELO}== Resumo ==${SEM_COR}"
echo -e "  ${VERDE}PASS: ${PASSOU}${SEM_COR}  ${VERMELHO}FAIL: ${FALHOU}${SEM_COR}"
[ "$FALHOU" -eq 0 ]
