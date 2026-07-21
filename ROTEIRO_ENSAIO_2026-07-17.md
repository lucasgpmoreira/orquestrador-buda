# Roteiro de Ensaio — 2026-07-17 (testar as mudanças de hoje)

Roteiro **curto e focado** para você validar agora, ao vivo, os três fixes de hoje:
**(A)** resposta didática sobre mudra, **(B)** mudra pegajoso da sessão, **(C)** log
com a `fonte` real. Fecha com um smoke do loop completo. O guião geral continua no
`ROTEIRO_ENSAIO.md`.

---

## Pré-voo (2 min, na ordem)

### 0. Deploy do gateway — só se quiser validar o teste C
O fix da `fonte` no log ainda **não** está no servidor. Sem ele, o robô funciona
igual, mas o log de voz mostra `[rag]` (roteamento) em vez da cascata real. Para o
teste C, suba antes:
```bash
cd ~/BUDA-SW/Small-Language-Model-for-general-proposals-Alterations
rsync -avz src/gateway/servidor_voz.py \
  $SRV:~/BUDA-SW/Small-Language-Model-for-general-proposals-Alterations/src/gateway/servidor_voz.py
ssh $SRV 'cd ~/BUDA-SW/Small-Language-Model-for-general-proposals-Alterations && docker compose restart gateway'
```

### 1. Túnel de pé (deixe rodando num terminal)
```bash
ssh -N -L 8001:localhost:8001 -L 8080:localhost:8080 $SRV
```

### 2. Saúde dos serviços (outro terminal)
```bash
curl -s localhost:8080/saude | python3 -m json.tool   # gateway + dependentes
curl -s localhost:8001/health                          # mudra-api
```
**Verde se:** o `/saude` lista os serviços como ok. Se algo faltar, resolva antes de
gastar bateria de ensaio.

### 3. Rota Tailscale direta (evita latência de DERP)
```bash
tailscale status | grep -i sirc   # deve dizer "direct", não "relay"/"DERP"
```

### 4. Subir o robô (no PC, com webcam/mic/som)
```bash
cd ~/BUDA-SW/attention-aware-toy && source .venv/bin/activate
CAMERA_INDEX=1 python -m src.app
```
Fique a ~1–1,5 m, rosto iluminado, olho no painel da direita (fica **verde** quando
reconhece o mudra).

---

# Testes prioritários (os fixes de hoje)

Cada um: **faça → diga → ✓ passou se**. Anote o que o terminal imprime.

### A. Resposta DIDÁTICA sobre o mudra (prompts.py — já no ar)
- **Faça:** encare a câmera (~2,5 s) fazendo **Abhaya** (mão direita erguida, palma
  para frente). Segure o gesto.
- **Diga (na sua vez, em inglês):** "What is this mudra?"
- **✓ passou se:** a resposta traz os **três** elementos —
  1. **nomeia:** "This is the Abhaya mudra, the gesture of fearlessness…";
  2. **descreve a formação** em tom impessoal ("formed by raising the right hand,
     palm facing outward");
  3. traz o **simbolismo** (destemor, proteção, dissipar o medo).
- **✗ falhou se:** vira bênção vaga sem nomear/descrever, OU ele reivindica o gesto
  em 1ª pessoa ("the gesture I make"). Repita também com **Vitarka** e **Dhyana**.

### B. Mudra PEGAJOSO — pergunta no passado, mão baixada (conductor.py — no PC)
> Este é o bug do log: "what was that mudra I made before?" respondia Namaskar.
- **Faça:** encare (~2,5 s) fazendo **Abhaya** → deixe ele começar a falar →
  **BAIXE a mão** (fique com as mãos relaxadas, fora do gesto).
- **Diga (na sua vez):** "What was that mudra I made before?"
- **✓ passou se:** ele responde sobre **Abhaya** (o gesto que abriu a interação),
  não Namaskar nem outro — mesmo com a mão já baixada.
- **✗ falhou se:** responde um mudra diferente → o `self._session_mudra` não pegou
  (me avise, revisamos o conductor).

### C. Log com a `fonte` REAL (gateway — só se fez o passo 0)
- **Faça:** qualquer turno de voz (ex.: repita o teste A ou B).
- **Observe** a linha no terminal do robô: `🗣  Buda [___]: …`
- **✓ passou se:** no turno de **voz** aparece `[rag+ollama]` (ou `[rag_verbatim]`/
  `[ollama_livre]`) — a cascata verdadeira, não mais só `[rag]`.
- **Se não fez o passo 0:** continua `[rag]`, e tudo bem — é só o rótulo de
  roteamento, não indica falha.

---

# Smoke do loop completo (rápido)

### 1. Baseline — não fala à toa
Passe sem encarar. **✓** silêncio; painel "Aguardando".

### 2. Só mudra não dispara
Olhe para o lado fazendo Abhaya. **✓** ele **não** fala; painel mostra o mudra como
tempero.

### 3. Olhar → reflexão espontânea
Encare ~2,5 s, mãos abaixadas. **✓** toca "eu te vejo", entra o "hmm…", fala curta e
**mais devagar** (TTS_SPEED=0.88).

### 4. Conversa por voz (corpus)
Na sua vez: "What is mindfulness?" / "How do I find peace?". **✓** transcrição bate no
rodapé e a resposta faz sentido.

### 5. Pergunta do corpus coreano novo (destilação de hoje)
Na sua vez, teste uma das 27 novas: **"What can I do about my anger?"** /
**"Where should I look for guidance in life?"** / **"Are we all connected?"**
**✓ passou se:** responde no tema (metta; "be a lamp unto yourself"; interconexão) —
confirma que o corpus mergeado está sendo recuperado ao vivo.

### 6. Silêncio → despedida
Depois de uma fala dele, fique calado. **✓** toca a despedida e encerra; não redispara
por ~15 s.

---

## Quick pass/fail — só os fixes de hoje

| Sintoma | Fix afetado | Provável causa |
|---|---|---|
| Bênção vaga em vez de nomear/descrever o mudra | A (prompts.py) | servidor não reiniciou após rsync do prompts.py |
| Responde mudra errado a "…before?" com mão baixada | B (conductor.py) | `_session_mudra` não gravou / app não recarregou o código |
| Log de voz ainda `[rag]` | C (gateway) | pulou o passo 0 (deploy do gateway) |
| Pergunta coreana nova não casa (score baixo) | corpus | servidor não reindexou o buddhism_en.jsonl |
| Voz muito rápida/lenta | — | ajustar `TTS_SPEED` (0.85–0.9) |
| Silêncio longo antes de responder | — | latência de rede; conferir rota Tailscale "direct" |

Ao terminar: me traga o **log da sessão** (as linhas `▶ Interação`, `🧑 Você`,
`🗣 Buda [...]`) e eu confirmo os três fixes de uma vez.
