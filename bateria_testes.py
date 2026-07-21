#!/usr/bin/env python3
"""
Bateria de testes práticos do robô do Buda — exercita os serviços de VERDADE e
reporta PASS/FAIL/WARN/SKIP, com código de saída != 0 se algo falhar.

Roda contra os serviços já de pé. Onde rodar:
  - No SERVIDOR: alcança tudo (gateway 8080, servidor 8500, mudra 8001, stt 9001,
    tts 9002) -> roda a bateria completa.
  - No PC com o túnel: alcança 8080 e 8001 -> roda o subconjunto; o resto vira SKIP.

Uso:
  python3 bateria_testes.py                 # usa as portas locais padrão
  BUDA_GATEWAY_URL=http://localhost:8080 python3 bateria_testes.py
  BUDA_SKIP_ROUNDTRIP=1 python3 bateria_testes.py   # pula o TTS->STT (mais lento)

Requer: requests  (pip install requests)
"""
import os
import sys
import time

try:
    import requests
except ImportError:
    print("Falta a lib 'requests'. Instale com:  pip install requests")
    sys.exit(2)

URLS = {
    "mudra": os.environ.get("BUDA_MUDRA_URL", "http://localhost:8001"),
    "gateway": os.environ.get("BUDA_GATEWAY_URL", "http://localhost:8080"),
    "servidor": os.environ.get("BUDA_SERVIDOR_URL", "http://localhost:8500"),
    "stt": os.environ.get("BUDA_STT_URL", "http://localhost:9001"),
    "tts": os.environ.get("BUDA_TTS_URL", "http://localhost:9002"),
}
# Endpoint de sonda para decidir se cada serviço está alcançável daqui.
PROBE = {"mudra": "/health", "gateway": "/saude", "servidor": "/saude",
         "stt": "/saude", "tts": "/saude"}

# Palavras que o texto ancorado no mudra Abhaya (destemor/proteção) deve conter.
ABHAYA_KW = ("abhaya", "fear", "protect", "safety", "reassur", "courage")

_TTY = sys.stdout.isatty()
def _c(code, s):
    return f"\033[{code}m{s}\033[0m" if _TTY else s
OK, BAD, WARN, SKIP, INFO = (
    _c("32", "PASS"), _c("31", "FAIL"), _c("33", "WARN"),
    _c("90", "SKIP"), _c("36", "INFO"),
)

reachable: set[str] = set()
counts = {"PASS": 0, "FAIL": 0, "WARN": 0, "SKIP": 0}


def report(status, name, detail=""):
    label = {"PASS": OK, "FAIL": BAD, "WARN": WARN, "SKIP": SKIP}[status]
    counts[status] += 1
    print(f"  [{label}] {name}" + (f" — {detail}" if detail else ""))


def probe_all():
    print(_c("1", "Sondando serviços alcançáveis daqui..."))
    for nome, base in URLS.items():
        try:
            r = requests.get(base + PROBE[nome], timeout=4)
            up = r.status_code == 200
        except requests.RequestException:
            up = False
        if up:
            reachable.add(nome)
        print(f"  {'✓' if up else '×'} {nome:9s} {base}")
    print()


def need(*servicos):
    """Retorna o nome do 1o serviço faltando (para SKIP), ou None se todos ok."""
    for s in servicos:
        if s not in reachable:
            return s
    return None


# ------------------------------------------------------------------ testes ----

def t_health_mudra():
    d = requests.get(URLS["mudra"] + "/health", timeout=5).json()
    classes = d.get("classes") or []
    assert len(classes) >= 10, f"esperava >=10 classes, veio {len(classes)}"
    return f"{len(classes)} classes"


def t_health_gateway():
    d = requests.get(URLS["gateway"] + "/saude", timeout=5).json()
    servicos = d.get("servicos", {})
    ruins = [k for k, v in servicos.items() if not v]
    assert d.get("status") == "ok" and not ruins, f"serviços ruins: {ruins}"
    return "stt/llm/tts ok"


def t_health_servidor():
    d = requests.get(URLS["servidor"] + "/saude", timeout=8).json()
    assert d.get("rag_ativo") is True, "rag_ativo=false"
    assert d.get("ollama_ativo") is True, "ollama_ativo=false (ver OLLAMA_HOST)"
    return f"modelo={d.get('modelo')}, rag+ollama ok"


def t_health_stt():
    d = requests.get(URLS["stt"] + "/saude", timeout=5).json()
    assert d.get("modelo"), "sem modelo"
    return f"modelo={d['modelo']} ({d.get('dispositivo')})"


def t_health_tts():
    d = requests.get(URLS["tts"] + "/saude", timeout=5).json()
    assert d.get("status") == "ok", "tts não ok"
    return f"voz_padrao={d.get('voz_padrao')}"


def t_interagir_gaze():
    payload = {"trigger": "gaze", "tts": {"enabled": False}}
    t0 = time.time()
    r = requests.post(URLS["gateway"] + "/interagir", json=payload, timeout=90)
    wall = round(time.time() - t0, 2)
    r.raise_for_status()
    d = r.json()
    texto = (d.get("texto") or "").strip()
    assert texto, "texto vazio"
    palavras = len(texto.split())
    fonte = d.get("fonte", "")
    assert fonte in ("rag+ollama", "rag_verbatim", "template"), f"fonte inesperada: {fonte}"
    extra = f"fonte={fonte}, {palavras} palavras, parede={wall}s, servidor={d.get('tempos',{}).get('total')}s"
    if palavras > 70:
        return ("WARN", f"resposta longa ({palavras} palavras) — {extra}")
    return ("PASS", extra)


def t_interagir_mudra_tempero():
    payload = {"trigger": "gaze", "mudra": {"label": "Abhaya", "probability": 0.9},
               "tts": {"enabled": False}}
    d = requests.post(URLS["gateway"] + "/interagir", json=payload, timeout=90).json()
    texto = (d.get("texto") or "").strip()
    assert texto, "texto vazio"
    low = texto.lower()
    if any(k in low for k in ABHAYA_KW):
        return ("PASS", "reflexão tempera o Abhaya (destemor/proteção)")
    return ("WARN", f"não citou o tema do Abhaya (pode variar): '{texto[:70]}'")


def t_perguntar_livre():
    payload = {"pergunta": "can I become rich?", "top_k": 3,
               "contexto": {"trigger": "voice"}}
    d = requests.post(URLS["servidor"] + "/perguntar", json=payload, timeout=90).json()
    resp = (d.get("resposta") or "").strip()
    assert resp, "resposta vazia"
    assert d.get("fonte") in ("ollama_livre", "rag+ollama", "rag_verbatim", "template", None), \
        f"fonte inesperada: {d.get('fonte')}"
    return f"fonte={d.get('fonte')}: '{resp[:60]}'"


def t_perguntar_mudra_grounding():
    """O FIX: 'what is this mudra?' + Abhaya no contexto -> resposta sobre Abhaya."""
    payload = {"pergunta": "what is this mudra?", "top_k": 3,
               "contexto": {"trigger": "voice", "mudra": {"label": "Abhaya", "probability": 0.9}}}
    d = requests.post(URLS["servidor"] + "/perguntar", json=payload, timeout=90).json()
    resp = (d.get("resposta") or "").strip().lower()
    assert resp, "resposta vazia"
    assert any(k in resp for k in ABHAYA_KW), \
        f"não ancorou no Abhaya (destemor/proteção): '{resp[:80]}'"
    return "ancorou no Abhaya corretamente"


def t_stt_roundtrip():
    """TTS sintetiza uma frase com termos do domínio; STT transcreve de volta."""
    frase = "Namaste. What is nirvana, and the Abhaya mudra?"
    wav = requests.post(URLS["tts"] + "/falar", json={"texto": frase}, timeout=60).content
    assert wav[:4] == b"RIFF", "TTS não devolveu WAV"
    files = {"audio": ("roundtrip.wav", wav, "audio/wav")}
    d = requests.post(URLS["stt"] + "/transcrever", files=files,
                      data={"idioma": "en"}, timeout=60).json()
    texto = (d.get("texto") or "").strip()
    assert texto, "transcrição vazia"
    if "nirvana" in texto.lower():
        return ("PASS", f"'nirvana' reconhecido: '{texto}'")
    return ("WARN", f"'nirvana' não saiu limpo (modelo/áudio): '{texto}'")


def t_latencia_rede():
    """5 chamadas rápidas: rede ~= parede - tempos.total do servidor."""
    payload = {"trigger": "gaze", "tts": {"enabled": False}}
    redes = []
    for _ in range(5):
        t0 = time.time()
        d = requests.post(URLS["gateway"] + "/interagir", json=payload, timeout=90).json()
        wall = time.time() - t0
        serv = d.get("tempos", {}).get("total", 0.0)
        redes.append(max(0.0, wall - serv))
    media = round(sum(redes) / len(redes), 3)
    detalhe = f"rede média {media}s (min {round(min(redes),3)} / max {round(max(redes),3)})"
    if media > 1.5:
        return ("WARN", detalhe + " — alta; suspeite de DERP/rede ruim")
    return ("PASS", detalhe)


# Cada entrada: (nome, função, serviços necessários).
TESTES = [
    ("saúde: mudra-api", t_health_mudra, ["mudra"]),
    ("saúde: gateway (stt/llm/tts)", t_health_gateway, ["gateway"]),
    ("saúde: servidor (rag+ollama)", t_health_servidor, ["servidor"]),
    ("saúde: STT", t_health_stt, ["stt"]),
    ("saúde: TTS", t_health_tts, ["tts"]),
    ("interagir: reflexão do gaze", t_interagir_gaze, ["gateway"]),
    ("interagir: mudra como tempero", t_interagir_mudra_tempero, ["gateway"]),
    ("perguntar: caminho livre (anti-alucinação)", t_perguntar_livre, ["servidor"]),
    ("perguntar: ancoragem no mudra (FIX)", t_perguntar_mudra_grounding, ["servidor"]),
    ("STT round-trip: termos do domínio", t_stt_roundtrip, ["tts", "stt"]),
    ("latência de rede (túnel)", t_latencia_rede, ["gateway"]),
]


def main():
    print(_c("1", "=== Bateria de testes — Robô do Buda ===\n"))
    probe_all()

    for nome, fn, req in TESTES:
        if nome.startswith("STT round-trip") and os.environ.get("BUDA_SKIP_ROUNDTRIP"):
            report("SKIP", nome, "BUDA_SKIP_ROUNDTRIP=1")
            continue
        falta = need(*req)
        if falta:
            report("SKIP", nome, f"{falta} inacessível daqui")
            continue
        try:
            out = fn()
            if isinstance(out, tuple):  # ("PASS"|"WARN", detalhe)
                report(out[0], nome, out[1])
            else:
                report("PASS", nome, out or "")
        except AssertionError as e:
            report("FAIL", nome, str(e))
        except requests.RequestException as e:
            report("FAIL", nome, f"erro de rede: {e}")
        except Exception as e:  # noqa: BLE001
            report("FAIL", nome, f"{type(e).__name__}: {e}")

    print()
    print(_c("1", "=== Resumo ===") +
          f"  {counts['PASS']} PASS  {counts['FAIL']} FAIL  "
          f"{counts['WARN']} WARN  {counts['SKIP']} SKIP")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
