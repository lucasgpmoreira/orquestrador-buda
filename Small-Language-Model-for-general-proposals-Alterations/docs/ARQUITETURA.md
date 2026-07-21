# Arquitetura

Este documento descreve em detalhe a arquitetura do projeto: os componentes,
como eles se comunicam, as decisões de design e como estender o sistema.

Para instruções de uso, veja o [README](../README.md).

---

## 1. Visão geral

O sistema treina e serve um **Small Language Model (SLM)** de domínio específico,
com duas modalidades de interação:

- **Texto** — prompt/pergunta entra, texto sai.
- **Voz** — áudio entra, áudio sai (transcrição → modelo → síntese).

A solução é **conteinerizada** (Docker) e organizada em **microsserviços**, cada
um com responsabilidade única. A orquestração é feita pelo `docker-compose.yml`.

```
                          ┌────────────────────────────────────────────────┐
                          │                  HOST / Docker                 │
                          │                                                │
  dados/*.jsonl ────────▶ │  ┌───────────┐         escreve     modelos/    │
                          │  │treinamento│  ──────────────────────────────▶│
                          │  └───────────┘                                 │
                          │                                                │
   POST /gerar            │  ┌────────────┐   lê     modelos/<nome>/       │
   POST /perguntar ─────▶ │  │  servidor  │◀───────────────────────────────│
   (texto)                │  │   :8000    │   lê     dados/ (RAG)          │
                          │  └─────▲──────┘                                │
                          │        │ HTTP                                  │
   POST /conversar        │  ┌─────┴──────┐    ┌──────────┐   ┌──────────┐ │
   (áudio) ─────────────▶ │  │  gateway   │───▶│   stt    │   │   tts    │ │
                          │  │   :8080    │───▶│  :9001   │   │  :9002   │ │
                          │  └────────────┘───▶└──────────┘   └──────────┘ │
                          │       orquestra      Whisper        Kokoro     │
                          └────────────────────────────────────────────────┘
```

---

## 2. Componentes

| Serviço       | Porta | Responsabilidade                                  | Carrega modelo?      | Estado |
|---------------|-------|---------------------------------------------------|----------------------|--------|
| `treinamento` | —     | Fine-tuning (LoRA) → `modelos/<nome>/`            | base (HF) + LoRA     | batch  |
| `servidor`    | 8000  | Geração (`/gerar`) e RAG (`/perguntar`)           | SLM treinado + MiniLM| longo  |
| `stt`         | 9001  | Transcrição de áudio (Whisper)                    | Whisper (CT2, CPU)   | longo  |
| `tts`         | 9002  | Síntese de voz (Kokoro)                           | Kokoro (82M)         | longo  |
| `gateway`     | 8080  | Orquestra o pipeline de voz                       | nenhum               | longo  |

Cada serviço de inferência carrega seu modelo **uma vez** na inicialização
(no `lifespan` do FastAPI) e o mantém em memória para reuso entre requisições.

---

## 3. Princípio de design: núcleo + casca

Todo serviço de voz segue a mesma separação em duas camadas:

```
   ┌──────────────────────────────┐
   │  Casca HTTP (FastAPI)         │   servidor_*.py
   │   - valida entrada (Pydantic) │   - rotas, status codes, lifespan
   │   - serializa saída           │   - tradução de exceções → HTTP
   └──────────────┬───────────────┘
                  │ chama
   ┌──────────────▼───────────────┐
   │  Núcleo (lógica pura)         │   transcritor.py / sintetizador.py / orquestrador.py
   │   - carrega o modelo          │   - sem dependência de FastAPI
   │   - faz a inferência          │   - testável isoladamente
   └──────────────────────────────┘
```

**Benefícios:**

- O núcleo pode ser **importado e testado** sem subir um servidor web.
- A casca é fina: troca de framework web não afeta a lógica de inferência.
- Espelha o padrão já usado em `src/utils/` (config, dados, modelo, recuperação).

| Serviço    | Núcleo (lógica)        | Casca (FastAPI)        |
|------------|------------------------|------------------------|
| `stt`      | `stt/transcritor.py`   | `stt/servidor_stt.py`  |
| `tts`      | `tts/sintetizador.py`  | `tts/servidor_tts.py`  |
| `gateway`  | `gateway/orquestrador.py` | `gateway/servidor_voz.py` |
| `servidor` | `utils/modelo.py`, `utils/recuperacao.py` | `servidor.py` |

---

## 4. Fluxo do pipeline de voz

Sequência de uma chamada `POST /conversar` no `gateway`:

```
 Cliente            gateway:8080         stt:9001        servidor:8000        tts:9002
   │                    │                   │                 │                  │
   │ POST /conversar    │                   │                 │                  │
   │ (audio multipart)  │                   │                 │                  │
   ├───────────────────▶│                   │                 │                  │
   │                    │ POST /transcrever │                 │                  │
   │                    │ (audio)           │                 │                  │
   │                    ├──────────────────▶│                 │                  │
   │                    │   {texto, idioma} │                 │                  │
   │                    │◀──────────────────┤                 │                  │
   │                    │                                     │                  │
   │                    │ POST /perguntar  {pergunta, top_k}  │                  │
   │                    ├────────────────────────────────────▶│                  │
   │                    │   {resposta, score, confiavel}      │                  │
   │                    │◀────────────────────────────────────┤                  │
   │                    │                                                        │
   │                    │ POST /falar  {texto, voz, velocidade}                  │
   │                    ├──────────────────────────────────────────────────────▶│
   │                    │   audio/wav (bytes)                                    │
   │                    │◀──────────────────────────────────────────────────────┤
   │ {transcricao,      │                                                        │
   │  resposta,         │                                                        │
   │  audio_base64,     │                                                        │
   │  tempos}           │                                                        │
   │◀───────────────────┤                                                        │
```

O `gateway` mede o tempo de cada etapa (`stt`, `llm`, `tts`, `total`) e os retorna
no campo `tempos`, útil para diagnóstico de gargalos.

### Modos de resposta (`modo`)

- **`rag`** (padrão) → chama `/perguntar`. A resposta vem do dataset curado por
  similaridade semântica — **factualmente correta por construção**.
- **`gerar`** → chama `/gerar`. O modelo continua o texto livremente — mais
  fluente, porém pode alucinar.

O gateway normaliza as duas formas de resposta para um esquema único antes de
sintetizar o áudio.

---

## 5. Contratos de API (entre serviços)

Os serviços se comunicam por **HTTP/JSON** (e `multipart` para áudio). Os
contratos são estáveis e independentes de implementação.

### `stt` — `POST /transcrever`
- **Entrada:** `multipart/form-data` → `audio` (arquivo), `idioma` (opcional).
- **Saída:** `{ texto, idioma, duracao_segundos, tempo_processamento, segmentos[] }`.

### `servidor` — `POST /perguntar`
- **Entrada:** `{ pergunta, top_k }`.
- **Saída:** `{ resposta, score, pergunta_correspondente, confiavel, alternativas[] }`.

### `servidor` — `POST /gerar`
- **Entrada:** `{ prompt, max_novos_tokens?, temperatura?, top_p? }`.
- **Saída:** `{ texto_gerado, tokens_gerados, tempo_segundos, modelo }`.

### `tts` — `POST /falar`
- **Entrada:** `{ texto, voz?, velocidade? }`.
- **Saída:** binário `audio/wav` (16-bit PCM, 24 kHz, mono).

### `gateway` — `POST /conversar`
- **Entrada:** `multipart/form-data` → `audio`, `idioma?`, `modo?`, `voz?`, `velocidade?`.
- **Saída:** `{ transcricao, idioma, resposta, modo, score?, confiavel?, audio_base64, formato_audio, tempos }`.

Cada serviço também expõe `GET /saude` para health check (usado pelo
`depends_on: condition: service_healthy` do compose) e `GET /docs` (Swagger UI).

---

## 6. Stack tecnológica e escolhas

| Camada            | Tecnologia                         | Por quê                                                            |
|-------------------|------------------------------------|--------------------------------------------------------------------|
| Modelo base       | `gpt2-medium` + LoRA               | Pequeno, treinável em datasets modestos; LoRA torna o fine-tune leve|
| RAG / embeddings  | `sentence-transformers` (MiniLM-L6)| Recuperação semântica rápida e factual; evita alucinação           |
| STT               | `faster-whisper` (CTranslate2)     | Whisper otimizado; CPU-only e autocontido; decodifica áudio via wheel do PyAV |
| TTS               | `kokoro` (KPipeline, 82M)          | TTS leve e de boa qualidade; saída 24 kHz                          |
| API               | `FastAPI` + `Pydantic` + `uvicorn` | Validação declarativa, docs automáticas, ASGI assíncrono           |
| Cliente interno   | `httpx` (async)                    | Chamadas HTTP assíncronas do gateway aos serviços                  |
| Conteinerização   | Docker + Compose                   | Isolamento de dependências, orquestração e passagem de GPU         |

### Imagens base

- `servidor`, `tts`, `treinamento`: `pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime`.
  CUDA 11.8 é o mínimo para GPUs Ada Lovelace (RTX 40xx). PyTorch já vem incluso.
- `stt`: `python:3.11-slim` — o `faster-whisper` roda sobre o CTranslate2, que é
  autocontido em CPU e não precisa de PyTorch nem de CUDA. Imagem pequena e build
  simples (todas as dependências vêm como wheels binários).
- `gateway`: `python:3.11-slim` — não carrega modelos, então dispensa CUDA e fica leve.

### Por que o STT é CPU/slim (e não CUDA)

A versão do `faster-whisper` casada com CUDA 11.8 (`0.10.x`) depende de `av==10.*`,
e o PyAV só publica **wheels binários a partir do `av 12`** — nessa base o pip
tentava **compilar o PyAV do código-fonte**, o que exige `pkg-config` + libs de
ffmpeg e quebra o build. As versões novas do `faster-whisper` (1.x) usam
`ctranslate2 4.x`, que para **GPU** exigiria CUDA 12 / cuDNN 9 — incompatível com
a base CUDA 11.8.

A saída limpa: como o CTranslate2 é **autocontido em CPU**, o STT usa
`faster-whisper 1.1.1` (que puxa `av` e `ctranslate2` como wheels) sobre uma
imagem **slim/CPU**. Resultado: build determinístico, imagem leve e latência
aceitável para os modelos `tiny`/`base`/`small`.

---

## 7. Estado, dados e persistência

```
   ./dados      ─(ro)─▶  servidor (RAG)            # datasets .jsonl
   ./modelos    ─(rw)─▶  treinamento               # escreve o modelo treinado
   ./modelos    ─(ro)─▶  servidor                  # lê o modelo para servir
   ./config     ─(ro)─▶  servidor, treinamento     # hiperparâmetros
   ./src        ─(ro)─▶  todos                      # código (editar sem rebuild)
   huggingface_cache (volume) ─▶ servidor, stt, tts # modelos baixados (Whisper,
                                                      Kokoro, MiniLM, base) — cache
```

- O volume nomeado **`huggingface_cache`** é compartilhado: os modelos baixados
  (Whisper, Kokoro, MiniLM, base GPT-2) persistem entre execuções, evitando
  re-download.
- O código `src/` é **montado como volume** em todos os serviços, então editar
  um arquivo no host reflete no container (após restart) **sem rebuild da imagem**.

---

## 8. Ciclo de vida e saúde

```
   docker compose up gateway
            │
            ├─ sobe stt   ── lifespan: carrega Whisper ── HEALTHCHECK /saude ──▶ healthy
            ├─ sobe tts   ── lifespan: carrega Kokoro  ── HEALTHCHECK /saude ──▶ healthy
            ├─ sobe servidor ─ lifespan: carrega SLM+RAG ─ HEALTHCHECK /saude ─▶ healthy
            │
            └─ depends_on (todos healthy) ─▶ sobe gateway ── /saude agrega os 3
```

O `gateway` só inicia depois que `stt`, `tts` e `servidor` estão **saudáveis**
(`depends_on: condition: service_healthy`). Seu `/saude` consulta os três e
retorna `ok` (todos no ar) ou `degradado`.

Tratamento de erros no gateway: falhas de um serviço viram `ErroServico` e são
traduzidas para `HTTP 502` indicando **qual** serviço falhou (`stt`/`llm`/`tts`),
facilitando o diagnóstico.

---

## 9. Como estender

### Trocar o idioma da voz (ex.: português)

- `LANG_CODE=p` e `VOZ_PADRAO=pf_dora` no serviço `tts`.
- `idioma=pt` nas chamadas de transcrição (ou deixe em autodetecção).
- Use um modelo/dataset em português no `servidor`.

### Trocar o modelo Whisper

- `MODELO_WHISPER=tiny|base|small|medium|large-v3`. Maior = mais preciso e mais lento.
- A imagem STT é CPU; ajuste `COMPUTE_TYPE_STT` (`int8` rápido, `float32` mais preciso).
  Para GPU seria necessária uma imagem com CUDA 12 + cuDNN e os pacotes CUDA do CTranslate2.

### Adicionar um novo serviço (ex.: detecção de idioma, tradução)

1. Crie `src/<servico>/nucleo.py` (lógica) + `src/<servico>/servidor_<servico>.py` (FastAPI).
2. Adicione `docker/Dockerfile.<servico>` + `docker/requirements.<servico>.txt`.
3. Registre o serviço no `docker-compose.yml` (porta, volumes, healthcheck).
4. Se for parte do pipeline de voz, adicione uma etapa no `gateway/orquestrador.py`.

### Escalar horizontalmente

Como cada serviço é stateless (modelo carregado em memória, sem sessão), é
possível rodar réplicas atrás de um balanceador. O gateway é o único ponto que
mantém o encadeamento, e ele próprio é stateless entre requisições.

---

## 10. Limitações e notas

- O SLM é pequeno: prefira **`/perguntar` (RAG)** para precisão; `/gerar` pode alucinar.
- STT em CPU é o padrão (robusto); a latência cresce com áudios longos e modelos maiores.
- O `/conversar` é **síncrono** (espera as três etapas). Para áudios longos,
  considere aumentar o `timeout` do cliente `httpx` no `orquestrador.py`.
- O áudio de resposta é devolvido em **base64** dentro do JSON — simples de
  consumir e depurar; para alto volume, um endpoint que devolva o WAV binário
  (streaming) seria mais eficiente.
```
