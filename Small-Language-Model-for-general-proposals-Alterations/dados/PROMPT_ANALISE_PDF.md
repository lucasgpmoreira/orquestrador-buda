# Prompt de Análise de PDF — Digest de Conteúdo para Distilação RAG

Use este prompt no **Claude** (claude.ai ou app), **anexando o PDF** sobre budismo.
Ele NÃO gera Q&A ainda — ele produz um **digest estruturado e fiel** do material,
feito para você **colar de volta na sessão do Claude Code** e pedir a transformação
em pacotes Q&A (intenção + paráfrase) e a checagem de lacunas contra o dataset atual.

> **Fluxo:** PDF → (este prompt) → digest estruturado → cola no Claude Code →
> eu gero o JSONL, comparo com `dados/buddhism_en.jsonl` (novo vs. duplicado) e
> aponto lacunas de intenção.

---

## Por que um passo separado?

- O PDF pode ser grande e cheio de ruído (índice, rodapés, repetições). O digest
  **limpa e organiza** o que é pertinente.
- A destilação fica muito melhor quando o conteúdo já vem **mapeado por intenção**
  (o quê / por quê / como fazer / passos / erros / quanto), porque o RAG precisa
  justamente dessa cobertura.
- Mantém a **fidelidade**: o digest cita trechos e marca o que a fonte cobre e o
  que NÃO cobre, evitando que mais adiante a gente invente "como fazer" que o
  material não tem.

---

## Como usar

1. Abra o Claude (claude.ai ou app) e **anexe o PDF**.
2. Cole o prompt abaixo. Ajuste o idioma de saída se quiser (padrão: inglês, para
   casar com `buddhism_en.jsonl`).
3. Copie o digest gerado.
4. Volte aqui no Claude Code e diga: *"toma o digest, gera os pacotes Q&A e veja
   lacunas contra o dataset"* (cole o digest junto).

---

## Prompt (copie tudo abaixo)

```
Você vai analisar o PDF anexado, que contém material sobre BUDISMO. Sua tarefa é
produzir um DIGEST ESTRUTURADO e FIEL do conteúdo pertinente, que será usado depois
para gerar dados de perguntas e respostas (Q&A) para um sistema de recuperação (RAG).
NÃO gere perguntas e respostas agora — gere apenas o digest no formato pedido.

REGRAS DE FIDELIDADE (importantes):
- Use SOMENTE informação contida no PDF. Não acrescente conhecimento externo.
- Onde algo for ambíguo, incompleto ou contraditório no texto, marque com [DÚVIDA: ...].
- Preserve a terminologia original (termos em páli/sânscrito) com a grafia do PDF.
- Para cada conceito, inclua 1–2 citações curtas e textuais do PDF (entre aspas),
  para garantir rastreabilidade.
- Escreva o digest em INGLÊS (o conteúdo final será em inglês). Mantenha texto puro.

FORMATO DA SAÍDA (Markdown):

# Digest: <título ou tema do PDF>
- Fonte: <título/autor se houver no PDF>
- Escopo: <1–2 frases sobre o que o material cobre>
- Idioma do conteúdo: <ex.: inglês>

## Glossário de termos-chave
- <termo (páli/sânscrito)>: <definição curta conforme o PDF>
- ...

## Tópicos
Para CADA conceito relevante do PDF, crie um bloco assim:

### <Nome do conceito>
- Resumo fiel: <2–4 frases, só com o que está no PDF>
- Citações: "<trecho textual curto>" ; "<outro trecho>"
- Cobertura de intenção pelo PDF (marque o que a fonte REALMENTE traz):
  - Definição (o que é): <conteúdo, ou "não coberto">
  - Propósito (por quê): <conteúdo, ou "não coberto">
  - Como fazer / praticar: <conteúdo, ou "não coberto">
  - Passo a passo: <conteúdo, ou "não coberto">
  - Erros comuns / cuidados: <conteúdo, ou "não coberto">
  - Quando / quanto / frequência: <conteúdo, ou "não coberto">
  - Exemplos / comparações: <conteúdo, ou "não coberto">

## Perguntas que o material consegue responder
Liste de 15 a 40 perguntas (uma por linha) que um estudante faria E que o PDF
responde, variando a intenção (o quê, por quê, COMO FAZER, passos, erros, quanto).
Não responda — apenas liste as perguntas.

## Lacunas e observações
- Intenções importantes que o PDF NÃO cobre (ex.: explica "o que é meditação" mas
  não "como meditar").
- Contradições, ambiguidades ou pontos que precisam de cuidado.

Gere agora o digest seguindo exatamente esse formato.
```

> **Saída em português:** troque "em INGLÊS" por "em PORTUGUÊS" no prompt. O
> projeto aceita os dois idiomas (campo `idioma`).

---

## O que fazer quando voltar aqui

Cole o digest e pode pedir, por exemplo:

- *"Gera os pacotes Q&A (intenção + paráfrase) a partir deste digest, em JSONL."*
- *"Compara com `dados/buddhism_en.jsonl`: o que é novo, o que é duplicado?"*
- *"Quais intenções ficaram como lacuna? Prioriza as de 'como fazer'."*
- *"Sonda estas perguntas no RAG atual e me diz onde tem buraco."*

A partir do digest, eu gero o `.jsonl`, valido, anexo ao dataset e reindexo o
servidor — fechando o loop de destilação.

---

## Dicas

- **Um PDF (ou capítulo) por vez:** digests menores e focados rendem Q&A melhores.
- **Confie nas marcações [DÚVIDA] e "não coberto":** elas são o mapa das lacunas —
  é exatamente onde vale buscar mais material em vez de inventar.
- **Guarde os digests:** salve cada um (ex.: `dados/digests/meditacao.md`) para
  rastrear de onde veio cada lote de Q&A.
```
