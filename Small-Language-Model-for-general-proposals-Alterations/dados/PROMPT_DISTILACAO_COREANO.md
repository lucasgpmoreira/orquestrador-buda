# Prompt de Destilação — Fonte de exame coreano → Q&A da persona do Buda (RAG)

Companheiro do [`PROMPT_DISTILACAO.md`](PROMPT_DISTILACAO.md) (v2). Aquele gera Q&A a
partir de **material solto** (PDF/texto). Este é para uma fonte específica e mais
difícil: o `old scrap/dataset.jsonl` — **1105 perguntas de prova de budismo coreano**
(tradição Jogye/조계종), no formato de fine-tuning:

```
{"text": "<|user|>\n<pergunta em coreano></s>\n<|assistant|>\n<gabarito em coreano></s>"}
```

Esse material **não pode entrar cru** no RAG: está em coreano, em formato SFT (não
`question`/`answer`), e boa parte é trivia de prova que não combina com uma estátua
reflexiva que fala inglês. Este prompt faz o pipeline inteiro: **filtrar → traduzir →
reescrever na persona → (opcional) parafrasear** para recall.

---

## Por que filtrar antes de traduzir

Dos 1105, só uma fração vira conteúdo bom para a persona. **Descarte** de saída:

- **Trivia coreana / institucional:** datas de feriados (음력), nomes de salões de
  templo (나한전, 신중단…), práticas específicas da Jogye, listas de nomes próprios.
- **Artefatos de formato de prova:** "qual NÃO é" (아닌/틀린/거리가 먼), preencher
  lacuna (괄호/㉠㉡), associar colunas (A-ㄱ, B-ㄴ), gabaritos de **um termo só**.
- **Qualquer item que dependa do enunciado da prova** para fazer sentido.

**Mantenha** conceitos **universais** do Dharma que fazem sentido para um visitante
de qualquer cultura: impermanência, compaixão, meditação/respiração, não-eu,
sofrimento e sua cessação, o caminho, sabedoria, ética, a vida do Buda, sutras
centrais (ex.: Sutra do Coração), aspiração à prática. Regra de ouro: *se um
visitante numa mostra de arte pudesse perguntar isso a uma estátua do Buda e receber
uma resposta serena e proveitosa, mantenha; senão, descarte.*

---

## A voz da persona (a reescrita mais importante)

A resposta curada é entregue **literalmente** e depois lida em voz alta (TTS inglês).
Ela deve soar como o Buda desta instalação:

- **Serena, calorosa, autocontida** — 2 a 4 frases, texto puro (sem markdown/listas).
- **Nada de linguagem de prova** — sem "a alternativa correta é", "assinale", números
  de questão, referências a "o texto acima".
- **Reformule o gabarito seco em ensinamento** — o termo técnico coreano vira uma
  ideia explicada com gentileza (ex.: 발심 → "arouse and keep the aspiration to
  practice"; 수식관 → "counting the breath to steady a scattered mind").
- **Termos em sânscrito/inglês corrente**, não a romanização coreana, quando houver
  equivalente universal (ānāpānasati, prajñā, nirvana, Heart Sutra…).
- **Restrição física:** o Buda é uma estátua e **não** forma gestos/mudras com as
  mãos; nunca escreva a resposta em 1ª pessoa reivindicando um gesto. (Segue o
  `SYSTEM_PROMPT_BUDA` do projeto.)
- **Não invente doutrina** além do que o item original afirma. Se o gabarito é fino
  demais para virar reflexão honesta, **descarte** em vez de alucinar.

---

## Formato de saída

Uma linha JSON por par, idêntico ao corpus do projeto (ex.: `dados/mudras_en.jsonl`):

```
{"tipo": "qa", "question": "<pergunta natural de visitante, em inglês>", "answer": "<passagem reflexiva autocontida, 2-4 frases>", "idioma": "en"}
```

- Só as linhas JSONL na saída — sem cabeçalho, numeração, comentários ou crases.
- Cada linha é um JSON válido; não repita a mesma `question` literal.

---

## (Opcional) Eixo de paráfrases — recall do RAG

O RAG indexa as **perguntas** e devolve a resposta da mais parecida. Para os conceitos
que você mantiver, gere **4 a 6 paráfrases** da pergunta apontando para a **mesma**
`answer` (texto idêntico), variando vocabulário e forma (direta, "Explain…", curta,
coloquial). Faça isso **depois** de decidir o conjunto final — não parafraseie lixo.

---

## O PROMPT (cole numa LLM forte — GPT-4+/Claude — com um LOTE colado abaixo)

```
Você prepara dados para o RAG de uma instalação de arte: uma estátua do Buda que
responde a visitantes, em INGLÊS, com voz serena e acolhedora.

Vou colar um LOTE de itens de uma prova de budismo coreano, cada um no formato:
{"text": "<|user|>\n<pergunta KO></s>\n<|assistant|>\n<gabarito KO></s>"}

Para o lote, execute NESTA ORDEM e devolva SOMENTE o JSONL final:

PASSO 1 — FILTRAR. Descarte itens de trivia coreana/institucional (datas de
feriados, nomes de salões de templo, doutrina específica da Jogye, listas de nomes),
artefatos de prova (perguntas "qual NÃO é", preencher-lacuna, associar colunas,
gabaritos de um único termo) e qualquer item que só faça sentido com o enunciado da
prova. Mantenha apenas conceitos UNIVERSAIS do Dharma que um visitante poderia
perguntar a uma estátua do Buda e receber resposta proveitosa.

PASSO 2 — TRADUZIR o sentido do item mantido, do coreano para o inglês, com fidelidade.

PASSO 3 — REESCREVER na persona:
  - "question": uma pergunta NATURAL, em inglês, que um visitante faria (não o
    enunciado da prova). Ex.: "How can I calm a restless mind?"
  - "answer": passagem AUTOCONTIDA, serena e calorosa, 2 a 4 frases, texto puro.
    Transforme o gabarito seco em ensinamento. Use termos correntes/sânscritos
    (ānāpānasati, prajñā, nirvana, Heart Sutra) em vez da romanização coreana.
    NÃO use linguagem de prova. NÃO invente doutrina além do item. A estátua NÃO faz
    gestos com as mãos — nunca reivindique um gesto em 1ª pessoa.
  - Se um item mantido for fino demais para virar reflexão honesta, descarte-o aqui.

PASSO 4 — (se solicitado) PARÁFRASES: para cada resposta final, gere 4 a 6 perguntas
diferentes com a MESMA answer (texto idêntico), variando vocabulário e forma.

FORMATO — uma linha JSON por par, exatamente:
{"tipo": "qa", "question": "...", "answer": "...", "idioma": "en"}
Devolva APENAS as linhas JSONL, sem cabeçalhos, numeração, comentários ou crases.

LOTE:
"""
<cole aqui ~40-60 linhas do dataset.jsonl>
"""
```

> Rode em **lotes de ~40-60 linhas** (o modelo filtra melhor e não estoura contexto).
> É esperado que a maioria seja descartada — 1105 itens devem render algumas dezenas
> de pares fortes, não centenas.

---

## Exemplo (uma linha real, do começo ao fim)

**Fonte (KO, item [3] do dataset):**
```
<|user|>
“불교를 믿기로 결심한 것도 중요하지만, 더 중요한 것은 … 정진해 나가는 일이다 … 이것이 ( )의 참다운 모습이다.”</s>
<|assistant|>
발심(發心)</s>
```
**Saída (EN, na persona):**
```
{"tipo": "qa", "question": "How do I stay committed to my spiritual practice?", "answer": "What matters is not only the moment you resolve to walk the path, but that you do not lose that resolve. True practice is to arouse the aspiration for awakening and then, day after day, walk on without laziness or discouragement.", "idioma": "en"}
```

Um piloto de 10 linhas já feito à mão está em `old scrap/piloto_coreano_en.jsonl` —
use como calibragem de tom.

---

## Validar e incorporar

Valide e incorpore como no v2 (mesma mecânica):

```bash
# 1. valida o lote gerado (formato + duplicatas) — reutilize o validador do PROMPT_DISTILACAO.md
python3 -c "
import json,sys
vistos=set(); dup=0
for i,l in enumerate(open('dados/coreano_en.jsonl'),1):
    l=l.strip()
    if not l or l.startswith('#'): continue
    d=json.loads(l)
    assert d.get('tipo')=='qa'
    q=d.get('question') or d.get('pergunta'); a=d.get('answer') or d.get('resposta')
    assert q and a
    if q.lower() in vistos: dup+=1
    vistos.add(q.lower())
print(f'Valido! {len(vistos)} unicas, {dup} duplicadas.')
"

# 2. anexe ao corpus servido pelo RAG (um arquivo por domínio; ou concatene num existente)
#    mantê-lo separado facilita reverter se o tom não agradar:
#    - separado:  CAMINHO_DADOS_EXTRA=/dados/coreano_en.jsonl
#    - ou juntar: cat dados/coreano_en.jsonl >> dados/buddhism_en.jsonl

# 3. reindexe (deploy real: rsync o .jsonl pro servidor e recrie/reinicie o servidor)
rsync -avz dados/coreano_en.jsonl $SRV:~/BUDA-SW/Small-Language-Model-for-general-proposals-Alterations/dados/
ssh $SRV 'cd ~/BUDA-SW/Small-Language-Model-for-general-proposals-Alterations && docker compose restart servidor'
#    confirme no log: "RAG ativo: N pares indexados"
```

> **Sonde depois:** faça perguntas reais (`/perguntar`) e cheque `score`/
> `pergunta_correspondente`. Onde casar errado ou com score baixo, destile só aquela
> lacuna — é o loop do v2.
