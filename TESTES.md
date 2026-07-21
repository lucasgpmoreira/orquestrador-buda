# Robô do Buda — Roteiros de Teste Prático

Playbook para validar o sistema antes e durante a mostra. Cada roteiro diz
**onde rodar** (servidor via SSH, ou PC local com o túnel de pé), traz comandos
de copiar-e-colar e um critério objetivo de **passou se**.

Convenções: `$SRV` = servidor (ex.: `sirc4120@100.110.173.12`). No PC, o túnel
(`autossh -L 8001 -L 8080`) precisa estar de pé para os testes que batem em
`localhost:8080/8001`. Ordem recomendada: 0 → 1 → 2 → 3 → 4 → 5 → 6.

---

## Roteiro 0 — Pré-voo: serviços de pé (no SERVIDOR)

Objetivo: confirmar que tudo subiu antes de qualquer teste.

```bash
ssh $SRV
cd ~/BUDA-SW/Small-Language-Model-for-general-proposals-Alterations

docker compose ps                         # servidor/stt/tts/gateway = running/healthy
ollama ps                                 # qwen2.5:7b carregado (ou carrega na 1a chamada)

curl -s localhost:8001/health | head -c 120; echo    # mudras: lista 10 classes
curl -s localhost:8500/saude                         # "rag_ativo":true,"ollama_ativo":true
curl -s localhost:8080/saude                         # "status":"ok","servicos":{stt,llm,tts:true}
curl -s localhost:9001/saude                         # "modelo":"medium" (ou distil-large-v3)
curl -s localhost:9002/saude                         # tts ok
```

**Passou se:** os quatro `/saude` retornam ok e o `docker compose ps` não mostra
nada em `Restarting`. Se `ollama_ativo:false` → ver DEPLOY.md (quase sempre é o
`OLLAMA_HOST=0.0.0.0`). Se um serviço caiu: `docker compose logs --tail=40 <nome>`.

---

## Roteiro 1 — Rede / latência (Tailscale) — o mais crítico na mostra

Objetivo: garantir rota **direta** (não DERP) e medir quanto a rede adiciona por
interação. Rode **no PC local**.

### 1a. Direta ou via relay?

```bash
tailscale status                 # ao lado do servidor: "direct" (bom) ou "relay 'xxx'" (ruim)
tailscale ping 100.110.173.12    # espere estabilizar; deve virar "pong ... via DIRECT"
```

**Passou se:** aparece **direct** e o ping fica abaixo de ~40 ms de forma estável.
Se disser "via DERP"/"relay": a rede local está forçando o relay — tente um
roteador 4G/5G seu em vez do WiFi do local (ver DEPLOY / notas de rede).

### 1b. Quanto a rede pesa por interação

Isola a rede do processamento: bate no `/interagir` e compara o tempo total de
parede com o `tempos.total` que o servidor reporta. Rode no PC (túnel de pé):

```bash
cd ~/BUDA-SW/attention-aware-toy
bash scripts/medir_latencia.sh 10
```

**Passou se:** "rede media" < 0,3 s (excelente, típico de rota direta). 0,3–1 s =
tolerável. > 1 s ou muito variável (jitter) = provável DERP ou rede congestionada
— o hum em loop segura a experiência, mas a responsividade sofre.

### 1c. Custo de transferir o áudio (payload)

O 1b usa `tts` desligado (mede só o RTT). Para incluir o download do WAV da
resposta, refaça com `tts` ligado e compare o "rede" — a diferença é o transporte
do áudio:

```bash
GW=localhost:8080 curl -s -o /dev/null -w "parede: %{time_total}s\n" \
  -X POST http://localhost:8080/interagir -H 'Content-Type: application/json' \
  -d '{"trigger":"gaze","tts":{"enabled":true,"voz":"am_michael","velocidade":0.88}}'
```

**Passou se:** o acréscimo sobre o 1b é pequeno (< 0,5 s). Se for grande, o áudio
cru está pesando na rede ruim → é quando vale a compressão Opus (me peça).

---

## Roteiro 2 — STT (transcrição) — "ele me entende?"

Objetivo: medir precisão e tempo da transcrição com voz real. Rode no SERVIDOR
(o `/transcrever` está em `localhost:9001`).

1. **Grave clipes seus, em inglês**, na máquina com microfone (frases que um
   visitante diria). Leve-os ao servidor (`scp clipe.wav $SRV:~/` ) ou tunele a
   9001. Inclua um **nome de mudra** e um **termo budista**:
   - `"what is this mudra?"`
   - `"what is nirvana?"`
   - `"what is the Dhyana mudra?"`
   - uma frase falada rápido, com algum ruído de fundo.

2. Transcreva cada um:

```bash
for f in clipe1.wav clipe2.wav clipe3.wav; do
  echo -n "$f -> "
  curl -s -X POST localhost:9001/transcrever -F "audio=@$f" -F "idioma=en" \
    | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['texto'],'|',d['tempo_processamento'],'s')"
done
```

**Passou se:** o texto bate com o que você falou, **incluindo** nirvana/Dhyana
(o `initial_prompt` do domínio deve segurar esses termos), e o tempo é aceitável
(< ~4 s por fala curta). Se errar termos → subir o modelo (`distil-large-v3` na
CPU, ou `large-v3` na GPU). Se o texto estiver bom mas o **áudio** soa abafado ao
ouvir o wav → o gargalo é o microfone, não o modelo (ajustar ganho/posição ou
`VAD_ENERGY_THRESHOLD`).

---

## Roteiro 3 — LLM / resposta (RAG + Ollama) — no PC (túnel) ou servidor

Objetivo: validar as três situações de resposta e as correções recentes.

### 3a. Reflexão espontânea do gaze (sem mudra)

```bash
curl -s -X POST localhost:8080/interagir -H 'Content-Type: application/json' \
  -d '{"trigger":"gaze","tts":{"enabled":false}}' \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['texto'])"
```

**Passou se:** vem uma reflexão curta, serena, 1–2 frases, sem terminar em pergunta.

### 3b. Mudra como TEMPERO (redesenho gaze-only)

```bash
curl -s -X POST localhost:8080/interagir -H 'Content-Type: application/json' \
  -d '{"trigger":"gaze","mudra":{"label":"Abhaya","probability":0.9},"tts":{"enabled":false}}' \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['texto'])"
```

**Passou se:** a reflexão **tange o Abhaya de leve** (destemor/proteção) sem virar
uma aula sobre o gesto — comparando com o 3a, dá para notar o tempero.

### 3c. Caminho livre (pergunta fora do corpus) — anti-alucinação do qwen

```bash
curl -s -X POST localhost:8500/perguntar -H 'Content-Type: application/json' \
  -d '{"pergunta":"can I become rich?","top_k":3,"contexto":{"trigger":"voice"}}' \
  | python3 -m json.tool
```

**Passou se:** resposta coerente na persona do Buda, relacionando o tema ao
budismo (não recusa, não inventa doutrina). `fonte` pode ser `ollama_livre`
(sem âncora) ou `rag+ollama` (se casou algo).

### 3d. Fix do "what is this mudra?" (ancoragem no mudra mostrado)

```bash
curl -s -X POST localhost:8500/perguntar -H 'Content-Type: application/json' \
  -d '{"pergunta":"what is this mudra?","top_k":3,"contexto":{"trigger":"voice","mudra":{"label":"Abhaya","probability":0.9}}}' \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['resposta'])"
```

**Passou se:** o `resposta` fala do **Abhaya** (não de Namaskar nem outro). Ignore
`pergunta_correspondente`/`alternativas` (vêm de uma busca paralela no texto cru).

---

## Roteiro 4 — Áudio local (mic + alto-falantes + cues) — no PC

Objetivo: confirmar entrada, saída e os earcons.

```bash
cd ~/BUDA-SW/attention-aware-toy && source .venv/bin/activate

# 1. Dispositivos disponíveis (achar nomes de mic/saída se precisar setar):
python -c "import sounddevice as sd; print(sd.query_devices())"

# 2. Ouvir os cues sintetizados (inclui o hum de 'pensando'):
python -c "from src.audio import cues, play_cue; \
import time; [ (play_cue(n), time.sleep(0.3)) for n in \
['noticed','your_turn','got_it','didnt_get','farewell'] ]"

# 3. Ouvir o hum em loop por ~4s (o filler de latência):
python -c "from src.audio import cues; import time; \
cues.start_cue('thinking', loop=True); time.sleep(4); cues.stop_cue()"
```

**Passou se:** você escuta os cinco earcons pelos alto-falantes e o hum contínuo
por 4 s cortando limpo. Sem som → `AUDIO_DEVICE=nome python -m src.app` (nome da
lista do passo 1). Mic mudo depois → `MIC_DEVICE=nome`.

---

## Roteiro 5 — Ensaio fim-a-fim (gaze-only) — no PC, ao vivo

Objetivo: validar a experiência completa. Túnel de pé, serviços ok.

```bash
cd ~/BUDA-SW/attention-aware-toy && source .venv/bin/activate
CAMERA_INDEX=1 python -m src.app
```

Roteiro de atuação e o que verificar:

1. **Mudra sem olhar** — faça só o Abhaya, sem encarar a câmera. **Passou se:** o
   Buda **NÃO fala** (mudra não é gatilho). O painel mostra o mudra com
   "(tempero da fala, nao dispara)" e o esqueleto da mão.
2. **Olhar fixo ~1 s** — encare a câmera. **Passou se:** toca "eu te vejo", entra
   o hum, e ele fala uma reflexão (mais lenta/contemplativa, `TTS_SPEED=0.88`).
3. **Olhar + Abhaya** — encare fazendo o mudra. **Passou se:** a reflexão tange o
   Abhaya de leve.
4. **Responder por voz** — depois da fala dele, faça uma pergunta em inglês.
   **Passou se:** toca "pode falar", você fala, toca "captei", o **hum persiste**
   enquanto processa, e ele responde. A transcrição no HUD bate com o que falou.
5. **Perguntar sobre o mudra por voz** — mostrando Abhaya, pergunte "what is this
   mudra?". **Passou se:** ele responde sobre **Abhaya**.
6. **Silêncio / sair do quadro** — fique em silêncio ou saia. **Passou se:**
   despedida ("vá em paz") e a sessão encerra; não dispara de novo por ~15 s
   (`INTERACTION_COOLDOWN`).

---

## Roteiro 6 — Robustez / falhas (no SERVIDOR + PC)

Objetivo: confirmar que o sistema degrada com graça, não trava. Faça um de cada
vez e **restaure depois**.

| Falha induzida | Como | Esperado (passou se) |
|---|---|---|
| TTS fora | `docker compose stop tts` | `/interagir` volta `texto` com `audio_base64:null`; robô mostra o texto no HUD sem áudio. Restaure: `docker compose start tts`. |
| Ollama fora | `sudo systemctl stop ollama` | `/interagir` volta `fonte:"rag_verbatim"` (texto curado sem reescrita). Restaure o ollama. |
| RAG sem match + Ollama fora | ollama parado + pergunta fora do corpus | `fonte:"template"` (frase fixa serena), nunca erro/silêncio. |
| Túnel cai | matar o autossh no PC | robô loga "gateway indisponível"; o **hum não trava para sempre** (timeout de 60 s corta e a sessão encerra). Reabrir o túnel. |
| Áudio ruim (VAD) | falar muito baixo | se não detecta fala em 6 s, encerra a conversa (silêncio). Ajuste `VAD_ENERGY_THRESHOLD`. |

---

## Checklist rápido do dia da mostra

- [ ] `docker compose ps` no servidor: tudo healthy; `ollama ps`: qwen2.5:7b.
- [ ] `tailscale ping` do PC: **direct**, latência estável (Roteiro 1a).
- [ ] `scripts/medir_latencia.sh`: rede média sob controle (Roteiro 1b).
- [ ] Ensaio fim-a-fim (Roteiro 5) passando nos 6 passos.
- [ ] `CAMERA_INDEX=1` (webcam certa), mic e alto-falantes conferidos (Roteiro 4).
- [ ] Plano B de rede (4G/5G próprio) à mão caso o WiFi do local force DERP.
