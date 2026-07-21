# Prompt de Destilação v2 — Q&A para RAG de Alta Precisão

Use este prompt no ChatGPT (GPT-4 ou superior) com um material de referência
anexado para gerar dados Q&A **otimizados para recuperação semântica (RAG)**.

> **Por que v2?** O RAG indexa as **perguntas** e devolve a resposta curada da
> pergunta mais parecida. Logo, a precisão depende de **duas coisas**: cobrir as
> **intenções** certas (não só "o que é", mas "como fazer", "passos", "erros"…) e,
> para cada resposta, oferecer várias **paráfrases** da pergunta. Este prompt gera
> exatamente isso.

---

## A ideia em dois eixos

```
            PARÁFRASES (recall) ─────────────────────────▶
            "How do I meditate?"  "Tips to meditate"  "Best way to meditate?"
   I    ┌───────────────────────────────────────────────────────┐
   N    │  Como fazer   →  [ resposta A ]  ← todas as paráfrases  │
   T    │  Passo a passo→  [ resposta B ]    apontam para a       │
   E    │  Erros comuns →  [ resposta C ]    MESMA resposta       │
   N    │  Quanto tempo →  [ resposta D ]                         │
   Ç    │  O que é      →  [ resposta E ]                         │
   Ã    │  Por que      →  [ resposta F ]                         │
   O    └───────────────────────────────────────────────────────┘
```

- **Eixo 1 — Intenção:** para cada conceito, cubra os *tipos* de pergunta.
- **Eixo 2 — Paráfrase:** para cada resposta, 4–6 formas de perguntar a mesma coisa.

Uma boa resposta curada deve ser **autocontida** (faz sentido sozinha, pois é o
que o usuário recebe literalmente).

---

## Como usar

1. Abra o ChatGPT (GPT-4 ou superior).
2. Anexe o material de referência (PDF, DOCX, TXT) **ou** cole o contexto no lugar indicado.
3. Cole o prompt abaixo. Ajuste o **idioma** (`en` ou `pt`) e o **tema** se quiser focar.
4. Copie a saída JSONL e anexe ao seu arquivo em `dados/` (ver "Como incorporar").

---

## Prompt

```
Você é um especialista em preparação de dados para sistemas de Recuperação Semântica (RAG).

Vou te dar um CONTEXTO (texto anexado ou colado abaixo). Gere pares de Pergunta & Resposta (Q&A)
em INGLÊS (idioma "en") cobrindo os conceitos mais importantes do contexto, otimizados para que
um sistema de RAG recupere a resposta certa para muitas formas de perguntar.

== OBJETIVO DE PRECISÃO (leia com atenção) ==
O RAG compara a pergunta do usuário com as PERGUNTAS do dataset e devolve a resposta da mais
parecida. Por isso você deve trabalhar em DOIS EIXOS:

EIXO 1 — COBERTURA DE INTENÇÃO. Para cada conceito relevante, gere respostas para os TIPOS de
pergunta que existirem no contexto, não apenas definições. Considere, quando fizer sentido:
  - O que é / definição
  - Por que / propósito
  - COMO FAZER / como praticar
  - Passo a passo / procedimento
  - Erros comuns / o que evitar
  - Quando / quanto / com que frequência
  - Exemplos / comparações

EIXO 2 — COBERTURA DE PARÁFRASE. Para CADA resposta, gere de 4 a 6 PERGUNTAS diferentes que a
tenham como resposta correta — variando o vocabulário e a forma (pergunta direta, imperativo
"Explain...", forma curta "Define X", coloquial). TODAS essas paráfrases devem usar EXATAMENTE
a MESMA resposta (texto idêntico).

== REGRAS DE FORMATO ==
1. Cada par é uma linha JSON independente, exatamente assim:
   {"tipo": "qa", "question": "...", "answer": "...", "idioma": "en"}
2. As respostas devem ser AUTOCONTIDAS, em texto puro (sem markdown), com 2 a 5 frases.
3. Use SOMENTE informação presente no contexto. Se o contexto não cobrir uma intenção (ex.: não
   explica "como fazer"), NÃO invente — apenas omita aquela intenção.
4. Não repita uma mesma pergunta literal duas vezes.
5. A saída deve conter APENAS as linhas JSONL — sem cabeçalhos, numeração, comentários ou crases.
6. Cada linha deve ser um JSON válido.

== EXEMPLO (formato e estilo esperados) ==
{"tipo": "qa", "question": "How do I meditate well?", "answer": "To meditate well, begin with a stable, comfortable posture and rest your attention on a single object, most often the breath. When the mind wanders, gently notice it and return to the breath without judging yourself; this returning is the practice. Start with short, regular daily sessions, since consistency matters more than length.", "idioma": "en"}
{"tipo": "qa", "question": "What is the best way to meditate?", "answer": "To meditate well, begin with a stable, comfortable posture and rest your attention on a single object, most often the breath. When the mind wanders, gently notice it and return to the breath without judging yourself; this returning is the practice. Start with short, regular daily sessions, since consistency matters more than length.", "idioma": "en"}
{"tipo": "qa", "question": "Tips for a good meditation practice", "answer": "To meditate well, begin with a stable, comfortable posture and rest your attention on a single object, most often the breath. When the mind wanders, gently notice it and return to the breath without judging yourself; this returning is the practice. Start with short, regular daily sessions, since consistency matters more than length.", "idioma": "en"}

CONTEXTO (se não houver arquivo anexado, use o texto abaixo):
"""
<cole aqui o contexto, ou deixe vazio se anexou um arquivo>
"""

Agora gere os pares Q&A seguindo os dois eixos e as regras de formato.
```

> **Versão em português:** troque "em INGLÊS (idioma \"en\")" por "em PORTUGUÊS
> (idioma \"pt\")", use os campos `"pergunta"`/`"resposta"` e `"idioma": "pt"`, e
> traduza o exemplo. O carregador do projeto aceita os dois idiomas.

---

## O loop de destilação (ir refinando com precisão)

Não destile no escuro — **meça** onde o RAG está fraco e feche as lacunas:

```
1. Definir contextos     → separe o material-fonte por tema
2. Destilar por intenção → rode o prompt cobrindo o quê/porquê/COMO/passos/erros
3. Incorporar + reindexar→ anexe ao .jsonl e reinicie o servidor (instantâneo)
4. Sondar lacunas        → rode perguntas reais e veja o score + a pergunta que casou
5. Onde o score for baixo OU a intenção casada estiver errada → destile só aquela lacuna
        ↺  repita
```

**Sondagem rápida de lacuna** (com o servidor no ar): se o melhor match tiver
score baixo ou for de outra intenção, há uma lacuna a curar.

```bash
curl -s -X POST http://localhost:8000/perguntar \
  -H "Content-Type: application/json" \
  -d '{"pergunta": "SUA PERGUNTA REAL AQUI", "top_k": 5}' | python3 -m json.tool
```

> Sinais de lacuna: `score` baixo, `confiavel: false`, ou `pergunta_correspondente`
> de uma intenção diferente (ex.: você perguntou "como fazer" e casou com "o que é").

---

## Como incorporar ao dataset

1. Salve a saída do ChatGPT como um arquivo temporário, ex.: `dados/novo_lote.jsonl`.
2. **Valide** (ver abaixo).
3. **Anexe** ao dataset servido pelo RAG (o `CAMINHO_DADOS` do servidor):
   ```bash
   cat dados/novo_lote.jsonl >> dados/buddhism_en.jsonl
   ```
4. **Reindexe** reiniciando o servidor (não precisa retreinar o modelo):
   ```bash
   NOME_MODELO=buddhism docker compose restart servidor
   ```
5. **Confirme** no log: `RAG ativo: N pares indexados`.

---

## Validação rápida do JSONL gerado

```bash
python3 -c "
import json, sys
arquivo = 'dados/novo_lote.jsonl'
vistos, dup = set(), 0
with open(arquivo) as f:
    for i, linha in enumerate(f, 1):
        linha = linha.strip()
        if not linha or linha.startswith('#'):
            continue
        try:
            d = json.loads(linha)
            assert d.get('tipo') == 'qa', 'tipo deve ser qa'
            q = d.get('question') or d.get('pergunta')
            a = d.get('answer') or d.get('resposta')
            assert q and a, 'pergunta/resposta ausente'
            if q.lower() in vistos: dup += 1
            vistos.add(q.lower())
        except Exception as e:
            print(f'Linha {i}: ERRO — {e}'); sys.exit(1)
print(f'Valido! {len(vistos)} perguntas unicas, {dup} duplicadas.')
"
```

---

## Dicas

- **Respostas autocontidas:** o usuário recebe a resposta literal — ela deve fazer
  sentido sozinha, sem depender da pergunta.
- **Não invente:** se o contexto não cobre uma intenção, deixe a lacuna — é melhor
  curar depois com material real do que alucinar.
- **Paráfrases de verdade:** varie vocabulário e forma; paráfrases quase idênticas
  ("How to meditate" vs "How to meditate?") agregam pouco.
- **Um arquivo por domínio:** ex.: `dados/agricultura_pt.jsonl`. Aponte o servidor
  com `CAMINHO_DADOS=/dados/<arquivo>.jsonl`.
- **Qualidade > quantidade:** poucos pacotes de intenção bem parafraseados batem
  dezenas de definições soltas.
```
