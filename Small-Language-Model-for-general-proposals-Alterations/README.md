# Small Language Model — com Pipeline de Voz

Projeto para **treinar** um pequeno modelo de linguagem em um domínio específico
(budismo, agricultura, etc.) e **servi-lo** como API — por **texto** e por **voz**.

Você pode:

- **Treinar** um modelo a partir de um `.jsonl` de perguntas e respostas.
- **Conversar por texto**: enviar um prompt e receber texto gerado (`/gerar`) ou
  uma resposta factual recuperada do dataset (`/perguntar`, RAG).
- **Conversar por voz**: enviar um **áudio**, que é transcrito (Whisper), passa
  pelo modelo (RAG por padrão) e volta como **áudio** falado (Kokoro).

Tudo **conteinerizado** com Docker e organizado em **microsserviços modulares**.

> Documentação de arquitetura detalhada: [`docs/ARQUITETURA.md`](docs/ARQUITETURA.md)

---

## Índice

- [Pré-requisitos](#pré-requisitos)
- [Visão geral da arquitetura](#visão-geral-da-arquitetura)
- [Início rápido (TL;DR)](#início-rápido-tldr)
- [Parte 1 — Dados](#parte-1--dados)
- [Parte 2 — Treinar um modelo](#parte-2--treinar-um-modelo)
- [Parte 3 — Servir por texto](#parte-3--servir-por-texto)
- [Parte 4 — Servir por voz (STT → LLM → TTS)](#parte-4--servir-por-voz-stt--llm--tts)
- [Parte 5 — Melhorar o RAG (curadoria por destilação)](#parte-5--melhorar-o-rag-curadoria-por-destilação)
- [Referência de endpoints](#referência-de-endpoints)
- [Configuração (variáveis de ambiente)](#configuração-variáveis-de-ambiente)
- [Testes](#testes)
- [Solução de problemas](#solução-de-problemas)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Parar e limpar](#parar-e-limpar)

---

## Pré-requisitos

- **Docker** + **Docker Compose** (Docker Desktop no Windows/Mac).
- (Opcional) **GPU NVIDIA** com driver ≥ 520 e NVIDIA Container Toolkit, para
  acelerar treino e inferência. Sem GPU, tudo funciona em CPU (mais lento).
- `curl` e (opcional) `jq` para testar a API.
- Um arquivo `.jsonl` com dados no formato Q&A (há exemplos em `dados/`).

> **Windows (Git Bash):** prefixe os comandos `docker compose run` com
> `MSYS_NO_PATHCONV=1` para evitar conversão dos paths internos do container.

---

## Visão geral da arquitetura

O sistema é dividido em **cinco serviços** independentes orquestrados pelo
`docker-compose.yml`:

```
                            ┌──────────────────────────────┐
   .jsonl  ──▶  treinamento │  fine-tuning (LoRA)          │ ──▶  modelos/<nome>/
                            └──────────────────────────────┘

   TEXTO
   prompt  ─────────────────▶  servidor (:8000)  ─────────▶  texto / resposta
                                /gerar  /perguntar(RAG)

   VOZ
                ┌──────────────────────────────────────────────────────────┐
   áudio  ──▶   │  gateway (:8080)                                          │
               │     1) ─▶ stt (:9001  Whisper)        áudio  → texto       │   ──▶  áudio
               │     2) ─▶ servidor (:8000 /perguntar)  texto  → resposta    │       (resposta
               │     3) ─▶ tts (:9002  Kokoro)          texto  → áudio       │        falada)
                └──────────────────────────────────────────────────────────┘
```

| Serviço       | Porta | Papel                                                        | Imagem base            |
|---------------|-------|--------------------------------------------------------------|------------------------|
| `treinamento` | —     | Fine-tuning (LoRA) e geração do modelo                       | pytorch + CUDA 11.8    |
| `servidor`    | 8000  | API de texto: `/gerar` (geração) e `/perguntar` (RAG)        | pytorch + CUDA 11.8    |
| `stt`         | 9001  | Speech-to-Text (Whisper): áudio → texto                      | python:3.11-slim (CPU) |
| `tts`         | 9002  | Text-to-Speech (Kokoro): texto → áudio                       | pytorch + CUDA 11.8    |
| `gateway`     | 8080  | Orquestra o pipeline de voz (áudio → áudio)                  | python:3.11-slim       |

**Por que microsserviços?** Cada modelo (LLM, Whisper, Kokoro) é pesado e tem
dependências próprias. Separá-los permite escalar/atualizar/reiniciar cada um de
forma isolada, e cada serviço tem um **núcleo testável** (sem framework web)
separado da **casca FastAPI**. Detalhes em [`docs/ARQUITETURA.md`](docs/ARQUITETURA.md).

---

## Início rápido (TL;DR)

```bash
# 1. Construir as imagens
docker compose build treinamento servidor stt tts gateway

# 2. Treinar um modelo (exemplo: budismo em inglês)
MSYS_NO_PATHCONV=1 docker compose run --rm -e NOME_MODELO=buddhism \
  treinamento python src/treinar.py \
    --dados /dados/buddhism_en.jsonl --nome buddhism \
    --config /app/config/config_treino.yml

# 3a. Servir por TEXTO
NOME_MODELO=buddhism docker compose up servidor
curl -X POST http://localhost:8000/perguntar \
  -H "Content-Type: application/json" \
  -d '{"pergunta": "What does Nirvana mean?"}'

# 3b. Servir por VOZ (sobe gateway + stt + tts + servidor)
NOME_MODELO=buddhism docker compose up gateway
curl -X POST http://localhost:8080/conversar \
  -F "audio=@pergunta.wav" -F "idioma=en" -F "modo=rag" \
  | jq -r .audio_base64 | base64 -d > resposta.wav
```

---

## Parte 1 — Dados

Os dados ficam em `dados/` como arquivos `.jsonl` (um JSON por linha). Dois tipos
são aceitos:

```jsonl
{"tipo": "qa", "question": "What does Nirvana mean?", "answer": "Nirvana is..."}
{"tipo": "texto", "content": "Buddhism arose in ancient India..."}
```

- **`qa`** — par pergunta/resposta. Campos aceitos em português (`pergunta`/`resposta`)
  ou inglês (`question`/`answer`). **É o tipo usado pela recuperação (RAG).**
- **`texto`** — parágrafo livre (`conteudo`/`content`). Usado apenas no treino.

Linhas em branco e começando com `#` são ignoradas.

### Gerando e melhorando os dados

Há dois prompts prontos em `dados/` para construir o dataset a partir de qualquer
material, e um fluxo de curadoria para deixar o RAG cada vez mais preciso —
veja [Parte 5 — Melhorar o RAG](#parte-5--melhorar-o-rag-curadoria-por-destilação).

Atalho: anexe o material no ChatGPT/Claude com [`dados/PROMPT_DISTILACAO.md`](dados/PROMPT_DISTILACAO.md),
copie a saída JSONL e salve como um novo `.jsonl` em `dados/`.

---

## Parte 2 — Treinar um modelo

Construa a imagem de treino (uma vez; ~4.5 GB no primeiro build):

```bash
docker compose build treinamento
```

Treine, trocando o arquivo e o nome do domínio:

```bash
MSYS_NO_PATHCONV=1 docker compose run --rm \
  -e NOME_MODELO=buddhism \
  treinamento \
  python src/treinar.py \
    --dados /dados/buddhism_en.jsonl \
    --nome buddhism \
    --config /app/config/config_treino.yml
```

O modelo treinado é salvo em `modelos/<NOME>/`. Hiperparâmetros (épocas, LoRA,
parâmetros de geração) ficam em [`config/config_treino.yml`](config/config_treino.yml)
— ajuste sem mexer no código.

---

## Parte 3 — Servir por texto

```bash
NOME_MODELO=buddhism docker compose up servidor
```

O servidor sobe em `http://localhost:8000`. Há dois caminhos de resposta:

### `/perguntar` — RAG (factual, **recomendado**)

Recupera a resposta mais semelhante do dataset curado por similaridade semântica.
A resposta **não é inventada** — vem dos dados, sendo factualmente correta.

```bash
curl -X POST http://localhost:8000/perguntar \
  -H "Content-Type: application/json" \
  -d '{"pergunta": "What does Nirvana mean?", "top_k": 3}'
```

### `/gerar` — geração livre (criativo, pode alucinar)

O modelo continua o prompt livremente. Mais fluente, porém sujeito a inventar fatos.

```bash
curl -X POST http://localhost:8000/gerar \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The Eightfold Path is", "max_novos_tokens": 150}'
```

Documentação interativa: `http://localhost:8000/docs`.

---

## Parte 4 — Servir por voz (STT → LLM → TTS)

O **gateway** recebe um áudio, transcreve (Whisper), responde (RAG por padrão) e
devolve a resposta falada (Kokoro) — tudo em **uma única chamada**.

### Construir e subir

```bash
docker compose build stt tts gateway
NOME_MODELO=buddhism docker compose up gateway
```

O `gateway` sobe automaticamente `stt`, `tts` e `servidor` (via `depends_on`) e
só fica pronto quando os três respondem saudáveis (`/saude`).

> No primeiro start, os modelos Whisper e Kokoro são baixados e ficam cacheados
> no volume `huggingface_cache` (não re-baixam nas próximas vezes).

### Pipeline completo — `/conversar`

```bash
curl -X POST http://localhost:8080/conversar \
  -F "audio=@pergunta.wav" \
  -F "idioma=en" \
  -F "modo=rag" \
  | jq -r .audio_base64 | base64 -d > resposta.wav
```

Campos do formulário (`multipart/form-data`):

| Campo        | Obrigatório | Padrão  | Descrição                                              |
|--------------|-------------|---------|--------------------------------------------------------|
| `audio`      | sim         | —       | Arquivo de áudio (wav, mp3, m4a, ogg, flac...)         |
| `idioma`     | não         | auto    | Código do idioma (`en`, `pt`...). Vazio = autodetecção |
| `modo`       | não         | `rag`   | `rag` (factual) ou `gerar` (criativo)                  |
| `voz`        | não         | padrão  | Voz do Kokoro (ex.: `af_heart`)                        |
| `velocidade` | não         | `1.0`   | Velocidade da fala (0.5–2.0)                           |

Resposta (JSON):

```json
{
  "transcricao": "What does Nirvana mean?",
  "idioma": "en",
  "resposta": "Nirvana is the state of liberation from suffering...",
  "modo": "rag",
  "score": 0.82,
  "confiavel": true,
  "audio_base64": "UklGRiQ...",
  "formato_audio": "wav",
  "tempos": {"stt": 1.4, "llm": 0.2, "tts": 0.9, "total": 2.5}
}
```

### Usar os serviços isoladamente

```bash
# Só transcrever (áudio → texto)
curl -X POST http://localhost:9001/transcrever \
  -F "audio=@fala.wav" -F "idioma=en"

# Só sintetizar (texto → áudio WAV)
curl -X POST http://localhost:9002/falar \
  -H "Content-Type: application/json" \
  -d '{"texto": "Hello, world.", "voz": "af_heart"}' \
  --output fala.wav
```

---

## Parte 5 — Melhorar o RAG (curadoria por destilação)

A precisão do `/perguntar` depende **só do dataset**: ele devolve a resposta da
pergunta mais parecida. Para deixá-lo mais preciso, você faz o dataset crescer
cobrindo **dois eixos**:

- **Intenção** — para cada conceito, cubra os *tipos* de pergunta (o quê, por quê,
  **como fazer**, passo a passo, erros, quanto), não só definições.
- **Paráfrase** — para cada resposta, várias formas de perguntar a mesma coisa
  (aumenta o *recall* da recuperação).

O projeto traz **ferramentas prontas** para um loop de curadoria sistemático:

```
1. Analisar material  → dados/PROMPT_ANALISE_PDF.md  (Claude + PDF) ─▶ digest
2. Destilar Q&A       → dados/PROMPT_DISTILACAO.md    (ChatGPT/Claude) ─▶ lote .jsonl
3. Mesclar + reindexar→ cat lote >> dataset ; restart servidor
4. Sondar lacunas     → bash testes/sondar_rag.sh
        ↺  repete nas lacunas que sobraram
```

**1. Analisar o material (opcional, recomendado para PDFs).**
Anexe o PDF no Claude com [`dados/PROMPT_ANALISE_PDF.md`](dados/PROMPT_ANALISE_PDF.md).
A saída é um *digest* estruturado e fiel, já mapeado por intenção e com as lacunas
da fonte marcadas — o insumo ideal para a destilação.

**2. Destilar Q&A.**
A partir do digest (ou direto do material), use [`dados/PROMPT_DISTILACAO.md`](dados/PROMPT_DISTILACAO.md)
para gerar *pacotes de intenção + paráfrase* no formato JSONL. Salve como um lote,
ex.: `dados/meu_lote_en.jsonl`.

**3. Validar, mesclar e reindexar** (no dataset servido pelo RAG — o do `CAMINHO_DADOS`):

```bash
# valide o lote (snippet em dados/PROMPT_DISTILACAO.md), então:
cat dados/meu_lote_en.jsonl >> dados/buddhism_en.jsonl
NOME_MODELO=buddhism docker compose restart servidor
# confirme no log: "RAG ativo: N pares indexados"
```

**4. Sondar lacunas** com o gap-finder:

```bash
bash testes/sondar_rag.sh        # usa testes/perguntas_sonda.txt
```

Ele roda uma lista de perguntas reais e marca **LACUNA** (score baixo, o RAG não
tem nada próximo) e **INTENÇÃO?** (casou com a intenção errada — ex.: "como fazer"
caindo em "o que é"). Use o resultado para escolher o próximo lote a destilar, e
repita o loop.

> **Reindexar ≠ retreinar.** O RAG lê o `.jsonl` na inicialização do servidor, então
> um `restart` incorpora os novos dados em segundos. Retreinar o modelo só é
> necessário para o caminho `/gerar` (geração livre).

---

## Referência de endpoints

### `servidor` (`:8000`)

| Método | Rota         | Descrição                                              |
|--------|--------------|--------------------------------------------------------|
| GET    | `/saude`     | Status do modelo e se o RAG está ativo                 |
| POST   | `/gerar`     | Gera texto a partir de um prompt                       |
| POST   | `/perguntar` | Recupera resposta factual do dataset (RAG)             |
| GET    | `/docs`      | Swagger UI                                             |

### `stt` (`:9001`)

| Método | Rota           | Descrição                                            |
|--------|----------------|------------------------------------------------------|
| GET    | `/saude`       | Status do modelo Whisper                             |
| POST   | `/transcrever` | Áudio (multipart) → texto                            |

### `tts` (`:9002`)

| Método | Rota      | Descrição                                                 |
|--------|-----------|-----------------------------------------------------------|
| GET    | `/saude`  | Status do pipeline Kokoro                                 |
| POST   | `/falar`  | Texto (JSON) → áudio WAV (binário)                        |

### `gateway` (`:8080`)

| Método | Rota          | Descrição                                              |
|--------|---------------|--------------------------------------------------------|
| GET    | `/saude`      | Status do gateway e dos 3 serviços dependentes         |
| POST   | `/conversar`  | Áudio → transcrição + resposta + áudio (base64)        |

---

## Configuração (variáveis de ambiente)

Copie o exemplo e ajuste:

```bash
cp .env.exemplo .env
```

| Variável            | Serviço   | Padrão                    | Descrição                                            |
|---------------------|-----------|---------------------------|------------------------------------------------------|
| `NOME_MODELO`       | servidor  | `meu_modelo`              | Pasta do modelo em `modelos/<nome>/`                 |
| `CAMINHO_DADOS`     | servidor  | `/dados/buddhism_en.jsonl`| Dataset do RAG (`/perguntar`). Vazio = RAG desligado |
| `LIMIAR_RAG`        | servidor  | `0.35`                    | Score mínimo p/ a recuperação ser "confiável"        |
| `PORTA`             | servidor  | `8000`                    | Porta exposta no host                                |
| `MODELO_WHISPER`    | stt       | `small`                   | `tiny`/`base`/`small`/`medium`/`large-v3`            |
| `DISPOSITIVO_STT`   | stt       | `cpu`                     | `cpu` (a imagem STT é CPU; ver nota de GPU abaixo)   |
| `COMPUTE_TYPE_STT`  | stt       | `int8`                    | Precisão em CPU: `int8` (rápido) ou `float32`        |
| `PORTA_STT`         | stt       | `9001`                    | Porta exposta no host                                |
| `LANG_CODE`         | tts       | `a`                       | Idioma Kokoro: `a`=EN-US, `b`=EN-UK, `p`=PT-BR...    |
| `VOZ_PADRAO`        | tts       | `af_heart`                | Voz padrão do Kokoro                                 |
| `PORTA_TTS`         | tts       | `9002`                    | Porta exposta no host                                |
| `MODO_PADRAO`       | gateway   | `rag`                     | Caminho de texto padrão: `rag` ou `gerar`            |
| `TOP_K`             | gateway   | `3`                       | Candidatos recuperados no modo RAG                   |
| `VOZ`               | gateway   | (vazio)                   | Voz usada pelo gateway (vazio = padrão do tts)       |
| `PORTA_GATEWAY`     | gateway   | `8080`                    | Porta exposta no host                                |

### GPU

- **STT** roda em **CPU** (imagem `python:3.11-slim`). O `faster-whisper` usa o
  CTranslate2, autocontido e rápido em CPU mesmo com modelos `small`/`base`.
  Habilitar GPU exigiria uma imagem com CUDA 12 + cuDNN e os pacotes CUDA do
  CTranslate2 — fora do escopo desta imagem CPU.
- **TTS** usa a GPU **automaticamente** se ela estiver disponível (passagem de GPU
  já configurada no `docker-compose.yml`); caso contrário, cai para CPU.
- **servidor** (LLM/RAG) também usa GPU quando disponível.

---

## Testes

**API de texto:**

```bash
bash testes/testar_api.sh          # usa a porta 8000
```

**Pipeline de voz** — usa a pasta `audios/`:

- Se existir **`audios/pergunta.wav`**, usa **o seu áudio** como entrada; senão,
  **gera** `audios/teste.wav` com o TTS.
- Salva a resposta falada do gateway em **`audios/resposta.wav`**.

```bash
bash testes/testar_voz.sh                          # portas padrão 9001 9002 8080
bash testes/testar_voz.sh 9001 9002 8080           # portas customizadas
AUDIO=/caminho/fala.mp3 bash testes/testar_voz.sh  # usa um áudio específico
IDIOMA=pt bash testes/testar_voz.sh                # idioma do áudio (padrão: en)
```

> Lembrete: a pasta `audios/` é só conveniência — o áudio é enviado por upload
> HTTP, então pode estar em qualquer lugar (`-F "audio=@/qualquer/caminho.wav"`).

**Cobertura do RAG (gap-finder)** — roda uma lista de perguntas reais contra o
`/perguntar` e marca onde o RAG está fraco (lacunas e casamentos de intenção
errada), para você saber o que destilar a seguir:

```bash
bash testes/sondar_rag.sh                       # usa testes/perguntas_sonda.txt
bash testes/sondar_rag.sh minhas_perguntas.txt  # sua própria lista
```

Edite `testes/perguntas_sonda.txt` com as perguntas que usuários realmente fazem
e rode após cada mudança no dataset. Veja o fluxo completo de curadoria em
[`dados/PROMPT_DISTILACAO.md`](dados/PROMPT_DISTILACAO.md).

---

## Solução de problemas

| Sintoma                                              | Causa provável / solução                                                                 |
|-----------------------------------------------------|-------------------------------------------------------------------------------------------|
| `Modelo '<nome>' não encontrado`                    | Treine antes (Parte 2) ou ajuste `NOME_MODELO` para uma pasta existente em `modelos/`.    |
| `/perguntar` responde 503 (RAG indisponível)        | Defina `CAMINHO_DADOS` para um `.jsonl` com entradas `qa` e reinicie o `servidor`.        |
| `gateway` não inicia / fica "degradado"             | Um dos serviços (`stt`/`tts`/`servidor`) não ficou saudável. Veja `docker compose logs`.  |
| STT muito lento                                     | Use um modelo menor: `MODELO_WHISPER=base` (ou `tiny`). A imagem STT roda em CPU.          |
| TTS falha ao iniciar                                | Falta `espeak-ng`/`libsndfile1` — reconstrua a imagem: `docker compose build tts`.        |
| Primeiro start demora                               | Download dos modelos (Whisper/Kokoro/base). Fica cacheado no volume `huggingface_cache`.   |
| GPU não detectada                                   | Verifique driver NVIDIA ≥ 520 e NVIDIA Container Toolkit. Sem GPU, tudo roda em CPU.       |

Ver logs de um serviço:

```bash
docker compose logs -f gateway      # ou stt / tts / servidor
```

---

## Estrutura do projeto

```
dados/
  buddhism_en.jsonl           # Dataset servido pelo RAG — Budismo (Q&A, EN)
  exemplo_budismo.jsonl       # Dados de exemplo — Budismo (Q&A, PT)
  exemplo_agricultura.jsonl   # Dados de exemplo — Agricultura (Q&A, PT)
  PROMPT_ANALISE_PDF.md       # Prompt: PDF → digest estruturado (Claude)
  PROMPT_DISTILACAO.md        # Prompt: material → Q&A JSONL (intenção + paráfrase)
  <meu_lote>_en.jsonl         # Lotes destilados (proveniência; mesclados no dataset)

modelos/                      # Modelos treinados (gerados automaticamente)

config/
  config_treino.yml           # Hiperparâmetros de treino e geração

src/
  treinar.py                  # Script de fine-tuning (LoRA)
  servidor.py                 # API de texto (LLM + RAG)
  utils/
    config.py                 # Leitura do YAML de configuração
    dados.py                  # Leitura/normalização do JSONL
    modelo.py                 # Carregamento do modelo e geração
    recuperacao.py            # Índice de recuperação semântica (RAG)
  stt/                        # Microsserviço Speech-to-Text (Whisper)
    transcritor.py            # Núcleo de transcrição (testável)
    servidor_stt.py           # Casca FastAPI — POST /transcrever
  tts/                        # Microsserviço Text-to-Speech (Kokoro)
    sintetizador.py           # Núcleo de síntese (testável)
    servidor_tts.py           # Casca FastAPI — POST /falar
  gateway/                    # Gateway de voz (orquestrador)
    orquestrador.py           # Cliente que encadeia STT → LLM → TTS
    servidor_voz.py           # Casca FastAPI — POST /conversar

docker/
  Dockerfile.treino           # Imagem de treinamento
  Dockerfile.servidor         # Imagem do servidor de texto
  Dockerfile.stt              # Imagem do STT (Whisper)
  Dockerfile.tts              # Imagem do TTS (Kokoro)
  Dockerfile.gateway          # Imagem do gateway de voz
  requirements.*.txt          # Dependências por serviço

testes/
  testar_api.sh               # Testes da API de texto
  testar_voz.sh               # Testes do pipeline de voz
  sondar_rag.sh               # Gap-finder: mede a cobertura do RAG
  perguntas_sonda.txt         # Lista de perguntas reais para a sonda

audios/                       # Áudios do pipeline de voz (entrada/saída dos testes)
  README.md                   # Como usar a pasta (o resto é ignorado pelo Git)

docs/
  ARQUITETURA.md              # Documentação de arquitetura detalhada

docker-compose.yml            # Orquestração dos 5 serviços
.env.exemplo                  # Modelo de variáveis de ambiente
```

---

## Parar e limpar

```bash
docker compose down                         # para os containers
docker compose down --rmi all --volumes     # remove imagens e volumes (libera disco)
```
