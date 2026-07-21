# Robô do Buda — Integração e subida na mostra

O orquestrador (este projeto) conecta três serviços:

```
[HOST]
  ollama serve (:11434, llama3.2:3b)
  attention-aware-toy (python -m src.app) — webcam + mic + alto-falantes
      ├─ emoção: in-process (EmotionDetector)
      ├─ mudra:  HTTP → http://localhost:8001 (Detector_Visual_de_mudras)
      ├─ fala proativa: POST http://localhost:8080/interagir (SLM gateway)
      └─ conversa por voz: POST http://localhost:8080/conversar (STT→RAG→TTS + contexto)
[Docker mudras]  mudra-api  (host 8001 → container 8000)
[Docker SLM]     gateway:8080 → servidor (host 8500, interno 8000) → tts:9002 / stt:9001
                 servidor → Ollama do host via host.docker.internal:11434
```

## Sequência de subida

```bash
# 1. Ollama no host
ollama serve &
ollama pull llama3.2:3b

# 2. API de mudras (host :8001)
cd ../Detector_Visual_de_mudras && docker compose up -d --build

# 3. Pipeline SLM (gateway :8080; sobe servidor+stt+tts por depends_on)
cd ../Small-Language-Model-for-general-proposals-Alterations
cp -n .env.exemplo .env   # confira PORTA=8500, OLLAMA_MODELO, CAMINHO_DADOS_EXTRA
docker compose up -d --build gateway

# 4. Robô (bare-metal: precisa de webcam, mic e alto-falantes)
cd ../attention-aware-toy
python -m src.app
```

O robô roda `wait_for_services()` no boot e só inicia quando a API de mudras
(`/health`) e o gateway (`/saude`) respondem.

## Checagens rápidas

```bash
curl localhost:8001/health          # mudra-api
curl localhost:8080/saude           # gateway (mostra stt/llm/tts)
curl localhost:8500/saude           # servidor SLM direto (rag_ativo, ollama_ativo)
curl localhost:11434/api/tags       # ollama
# De dentro do container do servidor (Linux precisa do extra_hosts já configurado):
docker compose exec servidor curl -s http://host.docker.internal:11434/api/tags
```

Teste ponta a ponta sem webcam (com uma foto de mudra):

```bash
python scripts/test_integration.py --image mudra.jpg                 # fala a resposta
python scripts/test_integration.py --image mudra.jpg --no-audio     # dry-run
python scripts/test_integration.py --image mudra.jpg --trigger gaze --save-wav out.wav
```

Teste direto do gateway:

```bash
curl -s -X POST localhost:8080/interagir -H 'Content-Type: application/json' \
  -d '{"trigger":"mudra","mudra":{"label":"Dhyana","probability":0.9},
       "emotion":{"label":"positive_expression","confidence":0.8}}' | jq .texto
curl -s -F audio=@pergunta.wav -F 'contexto={"trigger":"voice"}' \
  localhost:8080/conversar | jq -r .audio_base64 | base64 -d > resposta.wav
```

## Comportamento na mostra

1. **Olhar sustentado** (score ≥ 0.7 por 1 s) → o Buda fala uma reflexão
   espontânea (tema rotativo, tom adaptado à expressão aparente).
2. **Mudra sustentado** (3 detecções consecutivas, prob ≥ 0.6, ~1.5 s) → o
   Buda comenta o significado daquele mudra (cooldown de 60 s por classe).
3. Após falar, o robô **escuta** (janela de 6 s): se o visitante falar, a
   pergunta segue o fluxo mic → Whisper → RAG → reescrita Ollama → Kokoro, e o
   loop de conversa continua enquanto houver rosto na câmera.
4. Cooldown global entre interações: 15 s (`INTERACTION_COOLDOWN`).

Fallbacks: Ollama fora do ar → resposta curada verbatim; RAG sem correspondência
→ frases-template; TTS fora do ar → o robô loga o texto e segue em silêncio.

## Configuração (env vars do orquestrador — `src/config.py`)

| Var | Default | Uso |
|---|---|---|
| `MUDRA_API_URL` | `http://localhost:8001` | API de mudras |
| `SLM_GATEWAY_URL` | `http://localhost:8080` | Gateway SLM |
| `MUDRA_SAMPLE_FPS` / `MUDRA_MIN_PROB` / `MUDRA_CONSECUTIVE` | 2.0 / 0.6 / 3 | gatilho de mudra |
| `MUDRA_CLASS_COOLDOWN` / `INTERACTION_COOLDOWN` | 60 / 15 s | anti-spam |
| `AUDIO_ENABLED` / `AUDIO_DEVICE` / `MIC_DEVICE` | 1 / default / default | áudio |
| `LISTEN_WINDOW_SECONDS` / `VAD_ENERGY_THRESHOLD` | 6.0 / 0.01 | escuta (calibrar no local!) |
| `TTS_VOICE` | `af_heart` | voz Kokoro (inglês) |

## Problemas conhecidos / calibração no local

- **VAD por energia**: `VAD_ENERGY_THRESHOLD=0.01` foi pensado para ambiente
  silencioso; em mostra ruidosa, suba o valor (ou use fones/mic direcional).
- **PortAudio**: se `sounddevice` falhar no host, o fallback é tocar via
  `aplay`: `python -c ... | aplay` (ou trocar `play_wav_bytes` por subprocess).
- **Latência**: gatilho→áudio ≈ 2,5–7 s (Ollama + Kokoro). Se incomodar,
  reduza `OLLAMA_MODELO` (ex. `llama3.2:1b`) ou toque um som curto ao disparar.
- **Nomes sânscritos no TTS**: pronúncia ajustada em
  `src/utils/prompts.py::PRONUNCIA_TTS` (projeto SLM); valide as 10 classes.
