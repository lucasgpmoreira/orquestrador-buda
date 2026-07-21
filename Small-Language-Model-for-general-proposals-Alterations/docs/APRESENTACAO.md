# Roteiro de Slides — Small Language Model com Voz e RAG Curável

> **Como usar:** cole este conteúdo em uma IA geradora de slides (Gamma, Tome,
> Beautiful.ai, Canva, ou ChatGPT/Claude). Cada `## Slide` é um slide; os bullets
> são o corpo; o bloco `> Notas:` é a fala do apresentador (não vai no slide).
> Separador `---` entre slides. Sugestão de estilo: tech, limpo, com diagramas.

---

## Slide 1 — Capa

**De Texto a Voz: um Small Language Model conversacional, factual e curável**

- Pipeline de voz fim-a-fim (fala → resposta falada), conteinerizado e modular
- Respostas factuais via RAG — e um processo para torná-lo cada vez mais preciso

> Notas: Apresentar o projeto em uma frase: um assistente de domínio (budismo, no
> exemplo) que ouve, responde com base em conteúdo curado e fala de volta — tudo em
> Docker, com um método mensurável para melhorar a qualidade das respostas.

---

## Slide 2 — O ponto de partida

- Já existia: um modelo pequeno (GPT-2-medium + LoRA) servido por API de texto
- Dois caminhos: `/gerar` (geração livre, **alucina**) e `/perguntar` (**RAG**, factual)
- **Meta desta etapa:** dar **voz** ao sistema — falar com ele e ouvir a resposta

> Notas: O sistema original respondia só por texto. O objetivo foi adicionar
> entrada e saída por áudio, mantendo a arquitetura conteinerizada e modular.

---

## Slide 3 — A solução em uma imagem

- **Entra áudio → sai áudio**, em uma única chamada
- 3 etapas encadeadas: transcrever → responder → sintetizar

```
áudio ─▶ STT (Whisper) ─▶ texto ─▶ LLM/RAG ─▶ resposta ─▶ TTS (Kokoro) ─▶ áudio
```

> Notas: Esta é a espinha dorsal. Cada caixa virou um serviço independente. O
> usuário só interage com a ponta (o gateway), que orquestra o resto.

---

## Slide 4 — Arquitetura de microsserviços

| Serviço | Porta | Papel |
|---|---|---|
| `gateway` | 8080 | Orquestra o pipeline de voz (áudio→áudio) |
| `stt` | 9001 | Speech-to-Text — Whisper |
| `servidor` | 8000 | LLM + RAG (texto→resposta) |
| `tts` | 9002 | Text-to-Speech — Kokoro |
| `treinamento` | — | Fine-tuning do modelo (LoRA) |

> Notas: 5 serviços orquestrados por docker-compose. Por que separar? Cada modelo
> é pesado e tem dependências próprias; isolar permite escalar, atualizar e
> reiniciar cada um sem afetar os outros.

---

## Slide 5 — Princípio de design: núcleo + casca

- Cada serviço = **núcleo** (lógica pura, testável) + **casca** (FastAPI fina)
- Troca de framework não afeta a inferência; o núcleo roda sem subir servidor
- Contratos HTTP/JSON estáveis entre serviços

> Notas: Modularidade de verdade. Ex.: o transcritor (Whisper) é uma classe Python
> independente do FastAPI; a casca só valida entrada e devolve JSON. Isso facilita
> teste, manutenção e substituição de peças.

---

## Slide 6 — O pipeline de voz funcionando

- Endpoint único `POST /conversar`: áudio + idioma + modo
- Retorna: transcrição + resposta em texto + áudio (base64) + tempos por etapa

**Exemplo real:** *"What does Nirvana mean?"* (áudio)
→ transcrito → RAG (score 0.96) → resposta correta → **18 s de áudio falado**
→ **total: 1,3 s**

> Notas: Demonstração concreta. O gateway mede o tempo de cada etapa (STT, LLM,
> TTS) — ótimo para diagnosticar gargalos. A resposta volta como áudio pronto para
> tocar.

---

## Slide 7 — Engenharia real: 3 problemas, 3 correções

- **PyAV/`av` não compilava** → STT rebaseado em imagem slim/CPU com `faster-whisper 1.1.1` (wheels binários, sem compilar)
- **Kokoro quebrava** → `transformers` desabilitava o PyTorch (exigia torch ≥ 2.4) → **fixado em 4.51.3**
- **STT não subia** → `faster-whisper` importa `requests`, não mais incluso → **adicionado**

> Notas: O sistema não "funcionou de primeira" — e isso é normal. O valor está em
> diagnosticar a causa raiz (não chutar) e documentar o porquê em cada correção.

---

## Slide 8 — Validação ponta a ponta

| Teste | Resultado |
|---|---|
| TTS `/falar` | WAV 24 kHz válido ✅ |
| STT `/transcrever` | transcrição correta ✅ |
| Gateway `/saude` | stt, llm, tts todos OK ✅ |
| Pipeline `/conversar` | áudio→texto→RAG→áudio em 1,3 s ✅ |

> Notas: Não basta o build passar — validamos comportamento real, inclusive um
> "round-trip" (TTS gera áudio → STT transcreve de volta → confere).

---

## Slide 9 — O problema de qualidade do RAG

- Pergunta: *"how to make a good meditation"*
- Resposta recebida: a **definição** de meditação — não o "como fazer"
- Causa: **o RAG recupera, não raciocina** — devolve a resposta da pergunta mais parecida
- *"how to…"* ficou perto de *"explain meditation"* (score 0.70) → respondeu a definição

> Notas: Momento-chave. O RAG é factual justamente porque só devolve conteúdo
> curado — mas isso significa que ele só sabe o que está no dataset. Se falta a
> intenção "como fazer", ele cai na intenção mais próxima.

---

## Slide 10 — A estratégia: dois eixos

- O índice do RAG é construído sobre as **perguntas** → cobrir bem as perguntas = precisão
- **Eixo 1 — Intenção:** o quê / por quê / **como fazer** / passos / erros / quanto
- **Eixo 2 — Paráfrase:** 4–6 formas de perguntar a mesma coisa → mesma resposta

> Notas: Em vez de só "o que é X", cobrimos os tipos de pergunta. E cada resposta
> ganha várias paráfrases, aumentando a chance de casar com a frase do usuário.

---

## Slide 11 — O loop de destilação (com ferramentas)

```
1. Analisar PDF   → digest estruturado (prompt p/ Claude)
2. Destilar Q&A   → pacotes intenção+paráfrase (prompt p/ ChatGPT/Claude)
3. Mesclar+reindexar → restart do servidor (segundos, sem retreinar)
4. Sondar lacunas → gap-finder mede o que ainda falha
        ↺ repete nas lacunas
```

- 3 artefatos criados: `PROMPT_ANALISE_PDF.md`, `PROMPT_DISTILACAO.md`, `sondar_rag.sh`

> Notas: O diferencial é o passo 4: medir, não adivinhar. E reindexar não é
> retreinar — o RAG relê o arquivo na inicialização, então a melhoria é instantânea.

---

## Slide 12 — Caso real: do PDF ao RAG

- PDF de budismo → **digest fiel** (mapeado por intenção, com lacunas marcadas)
- Gerados **52 Q&A** (15 pacotes): Shamatha, Metta, mudras — só "como fazer/passos"
- Cruzamento: **0 duplicatas**, **11/15 preencheram lacunas reais**

**Antes → Depois**
- *"How do you form the Dhyana mudra?"* → casava com *"Dhammapada"* (0.56) → **1.00** ✅

> Notas: Exemplo concreto de uma rodada completa. Os mudras eram um buraco total —
> casavam com temas errados. Depois da curadoria, resposta exata.

---

## Slide 13 — O gap-finder em ação

- Roda uma lista de perguntas reais e classifica cada uma:
  - 🔴 **LACUNA** (score baixo) · 🟡 **INTENÇÃO?** (casou com a intenção errada) · 🟢 **OK**
- Pega a "lacuna disfarçada": *"how to…"* casando com *"what is…"* mesmo com score alto

> Notas: É o controle de qualidade do dataset. A categoria INTENÇÃO? é a mais
> valiosa — encontra erros que um score alto esconderia.

---

## Slide 14 — Resultados mensuráveis

- Dataset cresceu **+84 Q&A curados** na sessão → **418 pares** indexados
- Sonda de cobertura: de **5 OK** para **8 OK** (de 14)
- Lacunas fechadas com respostas **ancoradas no próprio dataset** (factuais)

| | Antes | Depois |
|---|---|---|
| OK | 5 | 8 |
| LACUNA | 3 | 1 |
| INTENÇÃO? | 2 | 1 |

> Notas: Progresso medido, não percebido. E a curadoria respeitou a factualidade:
> só ancoramos respostas no conteúdo já existente; o que não tinha fonte ficou
> separado para revisão humana.

---

## Slide 15 — Stack tecnológica

- **STT:** faster-whisper (CTranslate2) — CPU, sem ffmpeg
- **TTS:** Kokoro 82M — voz natural, 24 kHz
- **LLM/RAG:** GPT-2-medium + LoRA · embeddings MiniLM (sentence-transformers)
- **API:** FastAPI + Pydantic + httpx (async)
- **Infra:** Docker + Compose · 5 serviços · GPU opcional

> Notas: Tudo open-source e local. O RAG usa embeddings para recuperação semântica;
> o gateway conversa com os serviços via HTTP assíncrono.

---

## Slide 16 — Conclusão e próximos passos

- ✅ Voz fim-a-fim, modular e conteinerizada, validada em produção local
- ✅ RAG factual + **processo repetível e mensurável** para melhorá-lo
- **Próximos passos:** curar a partir de mais PDFs · RAG generativo (LLM forte sobre o contexto) · interface de gravação

> Notas: Encerrar com a mensagem central: não entregamos só um sistema, mas um
> *método* para mantê-lo factual e cada vez mais completo, guiado por medição.
