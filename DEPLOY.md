# Robô do Buda — Deploy: servidor GPU (via SSH) + PC local (webcam/mic/som)

Tutorial passo a passo para rodar os serviços pesados num **servidor com GPU**
e o orquestrador no **PC local**, onde estão webcam, microfone e alto-falantes.
Siga na ordem; cada seção tem uma verificação antes de avançar.

Todos os comandos usam `$SRV` para o servidor. Defina uma vez no seu shell
(ou no `~/.bashrc`):

```bash
export SRV=sirc4120@IP_DO_SERVIDOR
```

## Arquitetura

```
[SERVIDOR GPU]                          [PC LOCAL]
  ollama (:11434, qwen2.5:7b)             attention-aware-toy (python -m src.app)
  mudra-api    (Docker, :8001)   <-----     webcam + mic + alto-falantes
  SLM gateway  (Docker, :8080)   <-----     fala com localhost:8001/8080
    └─ servidor (:8500) / stt / tts       (portas chegam pelo TÚNEL SSH)
```

O truque: um túnel SSH encaminha as portas 8001 e 8080 do servidor para o
`localhost` do PC. O orquestrador não precisa de nenhuma configuração — os
defaults já apontam para `localhost:8001` e `localhost:8080`.

---

## Parte 1 — Servidor (via SSH)

### 1.1 Pré-requisitos no servidor

```bash
ssh $SRV

# Docker + Compose v2
docker --version && docker compose version

# GPU visível pelo Docker (NVIDIA Container Toolkit)
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
# Se falhar: sudo apt install nvidia-container-toolkit && sudo systemctl restart docker
```

### 1.2 Transferir o código (do PC local)

```bash
# No PC LOCAL — envia os 3 projetos (~70 MB), sem .git nem logs
cd ~/BUDA-SW
rsync -avz --exclude '.git' --exclude 'logs' --exclude '__pycache__' \
  attention-aware-toy Detector_Visual_de_mudras \
  Small-Language-Model-for-general-proposals-Alterations \
  $SRV:~/BUDA-SW/
```

(O `attention-aware-toy` vai junto só por conveniência/backup; ele roda no PC.)

### 1.3 Ollama no servidor (com GPU)

```bash
# No SERVIDOR
curl -fsSL https://ollama.com/install.sh | sh   # se ainda não tiver

# IMPORTANTE: o Ollama precisa escutar em 0.0.0.0, não só em 127.0.0.1,
# senão os containers Docker NÃO conseguem alcançá-lo via host.docker.internal.
# Se o Ollama roda como serviço systemd:
sudo systemctl edit ollama
#   Adicione:
#   [Service]
#   Environment="OLLAMA_HOST=0.0.0.0:11434"
sudo systemctl restart ollama
# OU, rodando manualmente:
OLLAMA_HOST=0.0.0.0:11434 ollama serve &

ollama pull qwen2.5:7b
curl -s localhost:11434/api/tags | grep qwen2.5 && echo "ollama OK"
```

> Se o servidor for exposto à internet, restrinja a porta 11434 no firewall
> (só localhost + rede Docker): `sudo ufw deny 11434`.

### 1.4 API de mudras

```bash
cd ~/BUDA-SW/Detector_Visual_de_mudras
docker compose up -d --build            # host :8001 -> container :8000
curl -s localhost:8001/health | head -c 200   # deve listar as 10 classes
```

### 1.5 Pipeline SLM (gateway + servidor + stt + tts)

```bash
cd ~/BUDA-SW/Small-Language-Model-for-general-proposals-Alterations
cp -n .env.exemplo .env
# Confira no .env: PORTA=8500, OLLAMA_MODELO=qwen2.5:7b,
#                  CAMINHO_DADOS_EXTRA=/dados/mudras_en.jsonl
docker compose up -d --build gateway    # sobe os 4 serviços (leva vários minutos na 1ª vez)
```

> **Sem GPU no teste?** Os serviços `servidor` e `tts` pedem GPU no compose
> (`deploy.resources`). Se o Docker reclamar de "could not select device
> driver", comente esses blocos `deploy:` no `docker-compose.yml` — tudo roda
> em CPU, só mais lento.

**Verificação (no servidor):**

```bash
curl -s localhost:8500/saude
# esperado: "status":"ok" ... "rag_ativo":true,"ollama_ativo":true
# ("gpt2 desativado" no nome do modelo é NORMAL — o fluxo do Buda não usa gpt2)

curl -s localhost:8080/saude
# esperado: "status":"ok","servicos":{"stt":true,"llm":true,"tts":true}

# Teste real de fala proativa:
curl -s -X POST localhost:8500/interagir -H 'Content-Type: application/json' \
  -d '{"trigger":"mudra","mudra":{"label":"Dhyana","probability":0.9}}'
# esperado: {"texto":"...", "fonte":"rag+ollama", ...}
```

Se `ollama_ativo:false`: volte ao passo 1.3 (quase sempre é o OLLAMA_HOST).
Se `fonte:"rag_verbatim"`: idem — o RAG funcionou mas o Ollama não respondeu.

---

## Parte 2 — Túnel SSH (no PC local)

```bash
# Encaminha as portas do servidor para o localhost do PC.
# Deixe este terminal aberto enquanto o robô roda:
ssh -N -L 8001:localhost:8001 -L 8080:localhost:8080 $SRV
```

Opcional, túnel que reconecta sozinho (recomendado para a mostra):

```bash
sudo apt install autossh
autossh -M 0 -N -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L 8001:localhost:8001 -L 8080:localhost:8080 $SRV
```

**Verificação (no PC local, com o túnel aberto):**

```bash
curl -s localhost:8001/health | head -c 100   # mudras respondendo através do túnel
curl -s localhost:8080/saude                  # gateway idem
```

> Para debugar o servidor SLM direto, adicione `-L 8500:localhost:8500`.

---

## Parte 3 — Robô no PC local

### 3.1 Ambiente Python

```bash
cd ~/BUDA-SW/attention-aware-toy
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.robot.txt   # mediapipe, opencv, sounddevice etc.
```

### 3.2 Teste sem webcam (foto estática)

```bash
# use a foto de exemplo do projeto de mudras ou qualquer foto sua fazendo um mudra
python scripts/test_integration.py \
  --image ../Detector_Visual_de_mudras/docs/example_preview.jpg --no-audio
# esperado: mudra detectado, expressão detectada, resposta do Buda no terminal

# agora com som (deve TOCAR a resposta nos alto-falantes):
python scripts/test_integration.py \
  --image ../Detector_Visual_de_mudras/docs/example_preview.jpg
```

### 3.3 Rodar ao vivo

```bash
python -m src.app
# Ele espera os serviços responderem ("Serviços prontos...") e abre as janelas.
```

**Roteiro de ensaio:**

1. Olhe fixo para a câmera por ~1 s → o Buda fala uma reflexão espontânea.
2. Depois da fala, ele escuta por 6 s ("Ouvindo o visitante...") → faça uma
   pergunta **em inglês** → ele transcreve, responde e volta a escutar.
3. Saia do quadro (ou fique em silêncio) → a sessão encerra.
4. Faça um mudra (ex.: Dhyana, mãos no colo) por ~2 s → ele comenta o mudra.
5. Confirme que ele NÃO dispara de novo em menos de 15 s (cooldown global).

---

## Parte 4 — Problemas comuns

### 4.0 Containers sem internet (build falha no `apt-get`/`pip`)

Sintoma: build morre com `Unable to connect to deb.debian.org` enquanto o apt
do host funciona. Causa: a rede bridge do Docker não tem saída para a internet.

**Workaround já aplicado no código**: os composes usam `network: host` nos
blocos de build, então o build usa a rede do host. Refaça o `docker compose up
-d --build`.

**Mas o runtime também precisa de internet** (baixar MiniLM/Whisper/Kokoro do
HuggingFace no primeiro boot). Teste a bridge:

```bash
docker run --rm python:3.11-slim python -c \
  "import urllib.request as u; print(u.urlopen('https://pypi.org', timeout=10).status)"
# esperado: 200. Se travar/timeout, conserte a bridge:
```

1. **Firewall (ufw)** — mais provável quando o SYN dá timeout:
   ```bash
   sudo ufw status   # se "active":
   sudo sed -i 's/DEFAULT_FORWARD_POLICY="DROP"/DEFAULT_FORWARD_POLICY="ACCEPT"/' /etc/default/ufw
   sudo ufw reload && sudo systemctl restart docker
   ```
2. **MTU (comum com Tailscale/VPN no host)** — conexão abre mas downloads travam:
   ```bash
   echo '{"mtu": 1280}' | sudo tee /etc/docker/daemon.json && sudo systemctl restart docker
   ```
3. **DNS** — erros de "could not resolve": adicione `"dns": ["8.8.8.8"]` ao
   `/etc/docker/daemon.json` e reinicie o Docker.

Repita o teste acima até dar 200, depois suba os serviços de novo.

| Sintoma | Causa provável | Correção |
|---|---|---|
| `ollama_ativo:false` no /saude | Ollama só em 127.0.0.1 | `OLLAMA_HOST=0.0.0.0:11434` (passo 1.3) |
| `fonte` sempre `rag_verbatim` | idem acima, ou modelo não baixado | `ollama pull qwen2.5:7b` |
| Gateway `stt/llm/tts:false` | container caiu | `docker compose logs servidor` (ou stt/tts) no servidor |
| "could not select device driver" | NVIDIA toolkit ausente | instalar toolkit ou comentar blocos `deploy:` |
| `curl localhost:8080` falha no PC | túnel caiu | reabrir o ssh -L / usar autossh |
| Robô nunca ouve a fala | VAD insensível ou mic errado | suba `VAD_ENERGY_THRESHOLD` p/ menos sensível (ruído) ou desça (não detecta); `MIC_DEVICE=nome` (liste com `python -c "import sounddevice;print(sounddevice.query_devices())"`) |
| Escuta dispara com ruído da sala | limiar baixo | `VAD_ENERGY_THRESHOLD=0.03 python -m src.app` (calibre no local) |
| Sem som na resposta | dispositivo de saída | `AUDIO_DEVICE=nome python -m src.app`; fallback: salvar WAV e tocar com `aplay` |
| Latência alta (>8 s) | modelo grande / CPU | baixe para `OLLAMA_MODELO=llama3.2:3b` no .env do servidor e `docker compose restart servidor` |
| Nome de mudra soa estranho no TTS | pronúncia | edite `PRONUNCIA_TTS` em `src/utils/prompts.py` (projeto SLM, no servidor) e `docker compose restart servidor gateway` |

**Depois de editar código no servidor** (pasta `src/` do SLM é montada como
volume): basta `docker compose restart servidor` (ou `gateway`) — sem rebuild.

**Ordem de religada completa** (ex.: após reiniciar o servidor):
ollama → mudra-api → gateway SLM → túnel SSH → `python -m src.app` no PC.
