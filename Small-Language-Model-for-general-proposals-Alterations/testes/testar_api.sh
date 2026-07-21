#!/bin/bash
# =============================================================================
# testes/testar_api.sh — Script de Teste da API REST
# =============================================================================
# Realiza uma série de testes no servidor de inferência para verificar se
# ele está funcionando corretamente.
#
# Pré-requisitos:
#   - Servidor em execução: NOME_MODELO=<nome_do_modelo> docker compose up servidor
#   - curl instalado
#
# Uso:
#   bash testes/testar_api.sh
#   bash testes/testar_api.sh --porta 8001  # Usa porta diferente
# =============================================================================

# --- Configurações ---
PORTA=${2:-8000}
URL_BASE="http://localhost:${PORTA}"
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

verificar_servidor() {
    echo ""
    echo "Verificando se o servidor está em execução em ${URL_BASE}..."
    if ! curl -s --max-time 5 "${URL_BASE}/saude" > /dev/null 2>&1; then
        echo -e "${VERMELHO}ERRO: Servidor não está acessível em ${URL_BASE}${SEM_COR}"
        echo "      Inicie o servidor com: NOME_MODELO=<nome_do_modelo> docker compose up servidor"
        exit 1
    fi
    echo -e "${VERDE}Servidor acessível!${SEM_COR}"
}

testar() {
    local nome="$1"
    local comando="$2"
    local esperado="$3"

    echo -n "  Testando: ${nome}... "

    resposta=$(eval "$comando" 2>&1)
    codigo_saida=$?

    if echo "$resposta" | grep -q "$esperado"; then
        echo -e "${VERDE}PASSOU${SEM_COR}"
        PASSOU=$((PASSOU + 1))
    else
        echo -e "${VERMELHO}FALHOU${SEM_COR}"
        echo "    Esperado: '${esperado}'"
        echo "    Recebido: $(echo "$resposta" | head -c 200)"
        FALHOU=$((FALHOU + 1))
    fi
}

# =============================================================================
# Execução dos testes
# =============================================================================

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║       Small Language Model — Testes da API           ║"
echo "╚══════════════════════════════════════════════════════╝"

verificar_servidor

echo ""
echo "--- Teste 1: Endpoint de saúde ---"
testar \
    "GET /saude retorna status ok" \
    "curl -s '${URL_BASE}/saude'" \
    '"status":"ok"'

echo ""
echo "--- Teste 2: Geração de texto básica ---"
testar \
    "POST /gerar retorna texto_gerado" \
    "curl -s -X POST '${URL_BASE}/gerar' \
        -H 'Content-Type: application/json' \
        -d '{\"prompt\": \"O Buda ensinou que\", \"max_novos_tokens\": 30}'" \
    '"texto_gerado"'

echo ""
echo "--- Teste 3: Geração com parâmetros customizados ---"
testar \
    "POST /gerar aceita temperatura e top_p" \
    "curl -s -X POST '${URL_BASE}/gerar' \
        -H 'Content-Type: application/json' \
        -d '{\"prompt\": \"A meditação consiste em\", \"max_novos_tokens\": 50, \"temperatura\": 0.5, \"top_p\": 0.8}'" \
    '"tokens_gerados"'

echo ""
echo "--- Teste 4: Validação de entrada inválida ---"
testar \
    "POST /gerar rejeita prompt vazio" \
    "curl -s -o /dev/null -w '%{http_code}' -X POST '${URL_BASE}/gerar' \
        -H 'Content-Type: application/json' \
        -d '{\"prompt\": \"\"}'" \
    "422"

echo ""
echo "--- Teste 5: Documentação interativa ---"
testar \
    "GET /docs retorna Swagger UI" \
    "curl -s '${URL_BASE}/docs'" \
    "swagger"

# =============================================================================
# Resumo dos resultados
# =============================================================================

TOTAL=$((PASSOU + FALHOU))
echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║                   RESULTADO DOS TESTES               ║"
echo "╚══════════════════════════════════════════════════════╝"
echo -e "  Passaram : ${VERDE}${PASSOU}/${TOTAL}${SEM_COR}"
if [ $FALHOU -gt 0 ]; then
    echo -e "  Falharam  : ${VERMELHO}${FALHOU}/${TOTAL}${SEM_COR}"
fi
echo ""

# Exibe um exemplo de uso após os testes
if [ $PASSOU -gt 0 ]; then
    echo -e "${AMARELO}Exemplo de uso da API:${SEM_COR}"
    echo ""
    echo "  curl -X POST ${URL_BASE}/gerar \\"
    echo "    -H 'Content-Type: application/json' \\"
    echo "    -d '{\"prompt\": \"Seu prompt aqui\", \"max_novos_tokens\": 150}'"
    echo ""
fi

# Retorna código de saída 1 se algum teste falhou
[ $FALHOU -eq 0 ]
