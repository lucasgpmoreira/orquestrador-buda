#!/bin/bash
# =============================================================================
# testes/sondar_rag.sh — Sonda de Cobertura do RAG (gap-finder)
# =============================================================================
# Roda uma LISTA de perguntas contra o endpoint /perguntar do servidor e mostra,
# para cada uma, o score de similaridade e a pergunta do dataset que casou,
# classificando o resultado:
#
#   LACUNA     — score abaixo do limiar: o RAG não tem nada parecido (curar!).
#   INTENCAO?  — casou com tema próximo, mas de INTENÇÃO diferente (ex.: você
#                perguntou "como fazer" e casou com "o que é"). Lacuna disfarçada.
#   REVISAR    — score mediano: vale conferir se a resposta serve.
#   OK         — bem coberto.
#
# Objetivo: achar os buracos do RAG de forma sistemática ANTES do usuário,
# rodando de uma vez muitas perguntas reais. É o passo 4 do loop de destilação.
#
# Pré-requisitos:
#   - Servidor no ar: NOME_MODELO=<modelo> docker compose up servidor (ou gateway)
#   - curl e python3
#
# Uso:
#   bash testes/sondar_rag.sh                          # usa testes/perguntas_sonda.txt
#   bash testes/sondar_rag.sh minhas_perguntas.txt     # outro arquivo
#   bash testes/sondar_rag.sh perguntas.txt 8000       # arquivo + porta
#   LIMIAR_LACUNA=0.55 LIMIAR_OK=0.9 bash testes/sondar_rag.sh   # ajustar faixas
# =============================================================================

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"

ARQUIVO=${1:-"${RAIZ}/testes/perguntas_sonda.txt"}
PORTA=${2:-8000}
URL="http://localhost:${PORTA}"

export TOP_K=${TOP_K:-3}
export LIMIAR_LACUNA=${LIMIAR_LACUNA:-0.60}   # abaixo disso = LACUNA
export LIMIAR_OK=${LIMIAR_OK:-0.85}           # a partir disso = OK

# Resolve o arquivo (aceita caminho relativo à raiz do projeto).
if [ ! -f "${ARQUIVO}" ] && [ -f "${RAIZ}/${ARQUIVO}" ]; then
    ARQUIVO="${RAIZ}/${ARQUIVO}"
fi
if [ ! -f "${ARQUIVO}" ]; then
    echo "ERRO: arquivo de perguntas não encontrado: ${ARQUIVO}"
    exit 1
fi

# Confere se o servidor está acessível e com RAG ativo.
saude=$(curl -s --max-time 5 "${URL}/saude" 2>/dev/null)
if [ -z "${saude}" ]; then
    echo "ERRO: servidor não acessível em ${URL}"
    echo "      Suba com: NOME_MODELO=<modelo> docker compose up servidor"
    exit 1
fi
if ! echo "${saude}" | grep -q '"rag_ativo":true'; then
    echo "ERRO: o RAG não está ativo neste servidor (endpoint /perguntar indisponível)."
    echo "      Defina CAMINHO_DADOS e reinicie o servidor."
    exit 1
fi

export URL ARQUIVO

python3 - <<'PY'
import os, json, sys, urllib.request

URL = os.environ["URL"]
ARQUIVO = os.environ["ARQUIVO"]
TOP_K = int(os.environ["TOP_K"])
LIMIAR_LACUNA = float(os.environ["LIMIAR_LACUNA"])
LIMIAR_OK = float(os.environ["LIMIAR_OK"])

VERDE="\033[0;32m"; VERMELHO="\033[0;31m"; AMARELO="\033[1;33m"; AZUL="\033[0;36m"; SEM="\033[0m"

def intencao(texto):
    """Classifica grosseiramente a INTENÇÃO da pergunta pela forma (heurística)."""
    t = texto.strip().lower()
    # quantidade vem antes de 'como', pois "how long/how many" são quantidade
    if any(k in t for k in ("how long", "how many", "how much", "how often", "quanto", "quantos", "quantas")):
        return "quanto"
    if t.startswith(("how", "como")) or "how to " in t or "how do" in t or "how can" in t or "how should" in t:
        return "como"
    if t.startswith(("why", "por que", "porque", "por quê")):
        return "porque"
    if t.startswith(("when", "quando")):
        return "quando"
    if t.startswith(("where", "onde")):
        return "onde"
    if t.startswith(("who", "quem")):
        return "quem"
    if t.startswith(("what", "which", "o que", "que ", "qual", "quais", "define", "explain", "explique", "defina")):
        return "definicao"
    return None

def perguntar(q):
    data = json.dumps({"pergunta": q, "top_k": TOP_K}).encode()
    req = urllib.request.Request(URL + "/perguntar", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

# Lê as perguntas (ignora vazias e comentários).
perguntas = []
with open(ARQUIVO, encoding="utf-8") as f:
    for linha in f:
        linha = linha.strip()
        if linha and not linha.startswith("#"):
            perguntas.append(linha)

if not perguntas:
    print("Nenhuma pergunta no arquivo."); sys.exit(0)

print()
print("╔════════════════════════════════════════════════════════════════════════╗")
print("║           Sonda de Cobertura do RAG  (gap-finder)                       ║")
print("╚════════════════════════════════════════════════════════════════════════╝")
print(f"  Arquivo: {ARQUIVO}")
print(f"  Perguntas: {len(perguntas)} | limiar LACUNA<{LIMIAR_LACUNA} | OK>={LIMIAR_OK} | top_k={TOP_K}")
print()

linhas = []
contagem = {"LACUNA": 0, "INTENCAO?": 0, "REVISAR": 0, "OK": 0}
for q in perguntas:
    try:
        r = perguntar(q)
    except Exception as e:
        print(f"  {VERMELHO}ERRO ao consultar '{q[:40]}': {e}{SEM}")
        continue
    score = float(r.get("score", 0.0))
    casou = r.get("pergunta_correspondente", "")
    iq, ic = intencao(q), intencao(casou)
    intent_mismatch = iq is not None and ic is not None and iq != ic

    if score < LIMIAR_LACUNA:
        v = "LACUNA"
    elif intent_mismatch:
        v = "INTENCAO?"
    elif score < LIMIAR_OK:
        v = "REVISAR"
    else:
        v = "OK"
    contagem[v] += 1
    linhas.append((score, v, q, casou, iq, ic))

# Ordena do pior para o melhor — as lacunas aparecem primeiro.
linhas.sort(key=lambda x: x[0])

cor = {"LACUNA": VERMELHO, "INTENCAO?": AMARELO, "REVISAR": AZUL, "OK": VERDE}
print(f"  {'score':>5}  {'veredito':<10} {'pergunta':<44} -> casou com")
print("  " + "-"*94)
for score, v, q, casou, iq, ic in linhas:
    extra = f"  [{iq}->{ic}]" if v == "INTENCAO?" else ""
    print(f"  {score:5.3f}  {cor[v]}{v:<10}{SEM} {q[:44]:<44} -> {casou[:30]}{extra}")

print("  " + "-"*94)
total = len(linhas)
print(f"  Resumo: "
      f"{VERMELHO}LACUNA {contagem['LACUNA']}{SEM} | "
      f"{AMARELO}INTENCAO? {contagem['INTENCAO?']}{SEM} | "
      f"{AZUL}REVISAR {contagem['REVISAR']}{SEM} | "
      f"{VERDE}OK {contagem['OK']}{SEM}   (de {total})")

a_curar = contagem["LACUNA"] + contagem["INTENCAO?"]
print()
if a_curar:
    print(f"  {AMARELO}{a_curar} pergunta(s) precisam de curadoria.{SEM} Próximo passo do loop:")
    print("    1. Destile Q&A para essas intenções (use dados/PROMPT_DISTILACAO.md).")
    print("    2. Anexe ao dataset e reindexe:")
    print("         cat dados/novo_lote.jsonl >> dados/buddhism_en.jsonl")
    print("         NOME_MODELO=<modelo> docker compose restart servidor")
    print("    3. Rode esta sonda de novo para confirmar que as lacunas fecharam.")
else:
    print(f"  {VERDE}Sem lacunas nesta lista. Cobertura boa!{SEM}")
print()
PY