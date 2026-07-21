# =============================================================================
# testes/relatorio_interacoes.py — Relatório das respostas do robô do Buda
# =============================================================================
# Varre as combinações de contexto (gatilho x mudra x expressão) contra o
# /interagir e imprime CADA resposta completa com suas estatísticas:
# pergunta RAG usada, fonte, score, latência e o texto integral.
# Também salva o relatório em Markdown para revisão da curadoria.
#
# Só usa a biblioteca padrão (sem pip install).
#
# Uso (no servidor, ou no PC com o túnel aberto):
#   python3 testes/relatorio_interacoes.py                    # varredura completa
#   python3 testes/relatorio_interacoes.py --rapido           # 1 emoção por mudra
#   python3 testes/relatorio_interacoes.py --repeticoes 3     # variação por combo
#   python3 testes/relatorio_interacoes.py --saida /tmp/r.md  # onde salvar o .md
# =============================================================================

import argparse
import json
import time
import urllib.error
import urllib.request

MUDRAS = [
    "Abhaya", "Dharmachakra", "Dhyana", "Hakini", "Karana",
    "Namaskar", "Uttarabodhi", "Vajra", "Vajrapradama", "Vitarka",
]
EMOCOES = ["positive_expression", "negative_expression", "neutral_expression"]


def chamar_interagir(url_base: str, contexto: dict, timeout: float = 60.0):
    """POST no /interagir; retorna (resposta_dict | None, latencia_s, erro)."""
    corpo = json.dumps(contexto).encode()
    req = urllib.request.Request(
        f"{url_base}/interagir", data=corpo,
        headers={"Content-Type": "application/json"},
    )
    inicio = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            dados = json.load(r)
        return dados, time.time() - inicio, None
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError) as e:
        return None, time.time() - inicio, str(e)


def montar_contexto(trigger: str, mudra: str | None, emocao: str | None) -> dict:
    ctx = {
        "trigger": trigger,
        "attention_state": "ATTENDING",
        "gaze_duration": 2.5,
        "interaction_count": 0,
        "session_id": "relatorio",
    }
    if mudra:
        ctx["mudra"] = {"label": mudra, "probability": 0.9}
    if emocao:
        ctx["emotion"] = {"label": emocao, "confidence": 0.8}
    return ctx


def main() -> int:
    parser = argparse.ArgumentParser(description="Relatório das respostas do /interagir")
    parser.add_argument("--url", default="http://localhost:8500", help="URL do servidor SLM")
    parser.add_argument("--rapido", action="store_true",
                        help="Só neutral_expression nos mudras (13 chamadas em vez de 33)")
    parser.add_argument("--repeticoes", type=int, default=1,
                        help="Chamadas por combinação (>1 mostra a variação)")
    parser.add_argument("--saida", default="/tmp/relatorio_interacoes.md",
                        help="Arquivo Markdown de saída")
    args = parser.parse_args()

    emocoes_mudra = ["neutral_expression"] if args.rapido else EMOCOES
    combos = [("mudra", m, e) for m in MUDRAS for e in emocoes_mudra]
    combos += [("gaze", None, e) for e in EMOCOES]

    linhas_md = [
        "# Relatório de interações — robô do Buda",
        f"\nServidor: `{args.url}` | {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"| {len(combos)} combinações x {args.repeticoes} repetição(ões)\n",
    ]
    latencias, fontes = [], {}

    for n, (trigger, mudra, emocao) in enumerate(combos, 1):
        rotulo = f"trigger={trigger}" + (f" mudra={mudra}" if mudra else "") + f" emocao={emocao}"
        print(f"\n{'=' * 78}\n[{n}/{len(combos)}] {rotulo}")
        linhas_md.append(f"\n## {n}. {rotulo}\n")

        for rep in range(1, args.repeticoes + 1):
            ctx = montar_contexto(trigger, mudra, emocao)
            dados, lat, erro = chamar_interagir(args.url, ctx)
            prefixo = f"  (rep {rep}) " if args.repeticoes > 1 else "  "

            if erro:
                print(f"{prefixo}ERRO em {lat:.1f}s: {erro}")
                linhas_md.append(f"- **ERRO** ({lat:.1f}s): `{erro}`")
                continue

            latencias.append(lat)
            fontes[dados["fonte"]] = fontes.get(dados["fonte"], 0) + 1

            print(f"{prefixo}pergunta_rag: {dados['pergunta_rag']}")
            if dados.get("tema"):
                print(f"{prefixo}tema sorteado: {dados['tema']}")
            print(f"{prefixo}fonte={dados['fonte']}  score={dados.get('score')}  latencia={lat:.2f}s")
            print(f"{prefixo}resposta: {dados['texto']}")

            linhas_md.append(
                f"- fonte=`{dados['fonte']}` score=`{dados.get('score')}` "
                f"latência=`{lat:.2f}s` pergunta_rag=_{dados['pergunta_rag']}_"
            )
            linhas_md.append(f"  > {dados['texto']}")

    # --- Resumo ---
    print(f"\n{'=' * 78}\nRESUMO")
    linhas_md.append("\n## Resumo\n")
    if latencias:
        resumo = (
            f"{len(latencias)} respostas | fontes: {fontes} | "
            f"latência min/média/máx: {min(latencias):.2f}s / "
            f"{sum(latencias) / len(latencias):.2f}s / {max(latencias):.2f}s"
        )
        print(f"  {resumo}")
        linhas_md.append(f"- {resumo}")
        verbatim = fontes.get("rag_verbatim", 0) + fontes.get("template", 0)
        if verbatim:
            aviso = f"ATENÇÃO: {verbatim} resposta(s) caíram em fallback — Ollama ok?"
            print(f"  {aviso}")
            linhas_md.append(f"- **{aviso}**")
    else:
        print("  Nenhuma resposta obtida — servidor fora do ar?")
        linhas_md.append("- Nenhuma resposta obtida.")

    with open(args.saida, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_md) + "\n")
    print(f"\nRelatório salvo em: {args.saida}")
    return 0 if latencias else 1


if __name__ == "__main__":
    raise SystemExit(main())
