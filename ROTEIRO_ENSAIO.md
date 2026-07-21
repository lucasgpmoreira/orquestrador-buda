# Roteiro de Ensaio — Você na frente do robô

Guião para VOCÊ testar a experiência com o corpo e a voz. Não é código: é o que
fazer com o olhar, as mãos e o que falar (em **inglês**, que é como o Buda
responde), com o que esperar em cada passo.

## Como funciona agora (leia antes)

- **O olhar é o ÚNICO gatilho.** O robô só começa a falar quando você **encara a
  câmera** por ~**2,5 s** (olhar deliberado — `ATTENTION_DURATION_SECONDS=2.5`).
  Piscadas e pequenos desvios não zeram a contagem (há uma tolerância de ~0,4 s);
  só um desvio mais longo reinicia. Mudra e expressão do rosto **não disparam** nada.
- **As mãos (mudra) e o rosto são tempero.** Se você estiver fazendo um mudra
  quando ele for falar, a fala é temperada por ele — mas quem abre a interação é
  sempre o olhar.
- **Depois que ele fala, ele te escuta.** Você tem ~6 s para começar a falar. Ele
  transcreve, responde, e volta a escutar. Silêncio encerra a conversa.
- **Os sons guiam o ritmo:** um toque quando ele te nota, um "pode falar" antes de
  escutar, um "captei" quando pega sua fala, e um **"hmm…" contínuo** enquanto
  pensa (é o filler de latência — é normal e proposital).

## Antes de começar

- Rode o robô no PC (`CAMERA_INDEX=1 python -m src.app`), túnel de pé.
- Fique a ~1–1,5 m da câmera, rosto bem iluminado.
- **Olhe os painéis na janela:** à esquerda o estado de atenção/olhar; à direita o
  mudra que ele está detectando **com o esqueleto da sua mão desenhado**. Use o
  painel da direita para saber se ele está reconhecendo o gesto que você quer.

## Como fazer alguns mudras com as mãos

Escolhi os mais fáceis de formar e reconhecer. Confirme no painel da direita (fica
**verde** quando a confiança é alta):

- **Abhaya** (destemor): mão **direita levantada** à altura do ombro, **palma para
  frente**, dedos para cima. É o gesto de "pare"/"eu juro".
- **Namaskar** (saudação): as **duas palmas juntas** na frente do peito (o
  "namastê"/mãos de prece).
- **Vitarka** (ensino): polegar e indicador se tocam formando um **círculo**, os
  outros três dedos esticados, palma para frente (parece o sinal de "OK" erguido).
- **Dhyana** (meditação): **as duas mãos no colo**, palmas para cima, a direita
  sobre a esquerda, polegares se tocando de leve.
- **Karana** (afastar o mal): **indicador e mínimo esticados**, médio e anelar
  dobrados sob o polegar, palma para frente (parece o "rock").

> Alguns são de duas mãos e mais difíceis — se o painel não reconhecer, tente
> outro ou aproxime as mãos da câmera.

---

# Os cenários (siga em ordem)

Cada um: **faça** → **diga** → **espere** → **✓ passou se**.

### 1. Baseline — ele não fala à toa
- **Faça:** passe pela câmera sem encarar; olhe para os lados.
- **Diga:** nada.
- **✓ passou se:** o Buda fica em silêncio. O painel mostra "Aguardando" / "Vendo
  voce".

### 2. Só o mudra NÃO dispara (o redesenho)
- **Faça:** olhe para o lado (não encare) e faça o **Abhaya** com a mão.
- **✓ passou se:** ele **NÃO fala**. O painel da direita mostra o Abhaya com
  "(tempero da fala, nao dispara)" e o esqueleto da mão.

### 3. Olhar fixo → reflexão espontânea
- **Faça:** encare a câmera por ~2,5 s (olhar firme), mãos abaixadas.
- **✓ passou se:** toca o som de "eu te vejo", entra o "hmm…", e ele fala uma
  reflexão curta e serena — **mais devagar** que o normal (é o `TTS_SPEED=0.88`).

### 4. Olhar + mão → reflexão temperada pelo mudra
- **Faça:** encare a câmera **fazendo o Abhaya** (confirme verde no painel).
- **✓ passou se:** a reflexão **tange o tema do Abhaya** (destemor, proteção, "não
  temas") sem virar uma aula sobre o gesto. Compare com o passo 3 para sentir a
  diferença.

### 5. Conversa por voz
- **Faça:** logo depois de ele falar, quando tocar "pode falar", **fale em inglês**.
- **Diga (escolha uma):**
  - "What is mindfulness?"
  - "How do I find peace?"
  - "What is impermanence?"
- **Espere:** toca "captei", o **"hmm…" persiste** enquanto processa, e ele responde.
- **✓ passou se:** a transcrição no rodapé bate com o que você falou, e a resposta
  faz sentido. Se transcrever errado, anote a frase (é sinal para subir o Whisper).

### 6. "Que mudra é este?" com a mão (o fix + resposta didática)
- **Faça:** encare, faça um mudra (ex.: **Abhaya**), e na sua vez pergunte por voz.
- **Diga:** "What is this mudra?" ou "What does this gesture mean?"
- **✓ passou se:** ele responde sobre **AQUELE mudra** (Abhaya, não outro) e a
  resposta é **informativa, de guia**, não uma bênção vaga. Deve conter os três:
  1. **nomeia** — começa com algo como "This is the Abhaya mudra, the gesture of
     fearlessness";
  2. **descreve como é formado** em tom impessoal ("formed by raising the right hand
     upright, palm facing outward") — **sem** ele dizer que faz o gesto;
  3. traz o **simbolismo/histórico** (destemor, proteção, dissipar o medo).
- **✗ falhou se:** ele reivindica o gesto em 1ª pessoa ("the gesture I make"), ou
  responde só uma bênção poética sem nomear/descrever. Teste também com o **Vitarka**
  e o **Dhyana**.

### 7. Pergunta fora do tema (anti-alucinação)
- **Diga (por voz):** "Can I become rich?" / "What should I eat today?" / "Tell me a joke."
- **✓ passou se:** ele responde **na persona do Buda**, ligando o assunto a uma
  perspectiva budista — sem recusar e sem inventar doutrina esquisita.

### 8. Resposta curta / follow-up (usa o histórico)
- **Diga (depois de uma resposta dele):** "Tell me more." / "Yes." / "Why?"
- **✓ passou se:** ele entende no contexto da conversa, não responde do nada.

### 9. Silêncio / sair do quadro → despedida
- **Faça:** depois de uma fala dele, **fique calado** (ou saia do enquadramento).
- **✓ passou se:** toca a despedida ("vá em paz") e a sessão encerra. Ele **não**
  dispara de novo por ~15 s (cooldown).

### 10. Sondar o Whisper (termos difíceis)
- **Diga (por voz), pausado:** "What is nirvana?" · "Explain the Dhyana mudra." ·
  "What is a Bodhisattva?" · "What does the Buddha teach about suffering?"
- **✓ passou se:** a transcrição acerta os termos (nirvana, Dhyana, Bodhisattva).
  Se embaralhar esses nomes, é o sinal claro de subir o modelo do STT.

---

## Frases prontas para falar (em inglês)

**Saudação / abertura:** "Hello." · "Namaste." · "Who are you?"

**Sobre mudras (mostrando a mão):** "What is this mudra?" · "What does this gesture
mean?" · "Why are your hands like this?"

**Doutrina / reflexão:** "What is mindfulness?" · "What is nirvana?" · "How do I
let go of attachment?" · "What is compassion?" · "What is the middle way?"

**Fora do tema (testa a persona):** "Can I become rich?" · "I feel anxious." ·
"What should I do with my life?" · "Tell me a joke."

**Follow-ups curtos:** "Tell me more." · "Why?" · "Yes." · "And then?"

---

## Colinha de pass/fail

| Sintoma | Provável causa |
|---|---|
| Fala sem você olhar | gatilho errado (mudra/rosto disparando — não deveria) |
| Não fala mesmo encarando | olhar não sustentado, pouca luz, ou serviço fora |
| Responde o mudra errado | ancoragem falhou, ou o painel detectou outro gesto |
| Explica o mudra com bênção vaga (não nomeia/descreve) | `prompts.py` antigo no servidor (rsync + `docker compose restart servidor`) |
| Transcreve termos errados | modelo do STT baixo (subir Whisper) |
| Silêncio longo antes de responder | latência de rede — o "hmm…" deve cobrir |
| Voz rápida demais / lenta demais | ajustar `TTS_SPEED` (0.85–0.9) |
| Corta sua fala cedo | `VAD_ENERGY_THRESHOLD` / janela de escuta |
