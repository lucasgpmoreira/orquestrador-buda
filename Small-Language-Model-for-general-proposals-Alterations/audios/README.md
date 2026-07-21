# audios/

Pasta para os áudios do pipeline de voz (entrada e saída dos testes).

> **Importante:** colocar o áudio aqui é apenas **conveniência/organização**. O
> áudio é enviado por **upload HTTP** (`multipart/form-data`) ao gateway, então
> pode estar em qualquer lugar do seu computador — basta apontar o caminho no
> `curl` com `-F "audio=@/caminho/arquivo.wav"`.

## Como usar com o script de teste

O `testes/testar_voz.sh` usa esta pasta automaticamente:

1. Se existir **`audios/pergunta.wav`**, ele usa **o seu áudio** como entrada.
2. Senão, ele **gera** `audios/teste.wav` com o próprio TTS.
3. A resposta falada do gateway é salva em **`audios/resposta.wav`**.

Para usar sua própria gravação, salve-a como `audios/pergunta.wav` e rode:

```bash
bash testes/testar_voz.sh
```

Ou aponte qualquer arquivo via variável de ambiente:

```bash
AUDIO=/caminho/para/minha_fala.mp3 bash testes/testar_voz.sh
```

## Formatos aceitos

wav, mp3, m4a, ogg, flac (decodificados pelo PyAV — sem conversão prévia).

## Gerar um áudio de teste manualmente

```bash
curl -s -X POST http://localhost:9002/falar \
  -H "Content-Type: application/json" \
  -d '{"texto": "What does Nirvana mean?"}' --output audios/pergunta.wav
```
