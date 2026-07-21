# =============================================================================
# servidor.py — Servidor de Inferência com FastAPI
# =============================================================================
# Serve o modelo treinado via API REST usando FastAPI.
# O modelo é carregado uma vez na inicialização e reutilizado em todas as requisições.
#
# Uso dentro do container Docker (via docker-compose):
#   docker compose up servidor
#
# Endpoints disponíveis:
#   GET  /saude          — Verifica se o servidor está funcionando
#   POST /gerar          — Gera texto a partir de um prompt
#   GET  /docs           — Documentação interativa (Swagger UI)
#   GET  /redoc          — Documentação alternativa (ReDoc)
#
# Exemplo de uso:
#   curl -X POST http://localhost:8000/gerar \
#     -H "Content-Type: application/json" \
#     -d '{"prompt": "O Budismo ensina que", "max_novos_tokens": 150}'
# =============================================================================

import logging
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

# Adiciona o diretório pai ao path para permitir importações relativas
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.utils.config import carregar_config, obter_valor
from src.utils.dados import carregar_pares_qa
from src.utils.modelo import (
    carregar_modelo_base,
    carregar_tokenizador,
    gerar_texto,
    obter_dispositivo,
    obter_dtype,
)
from src.utils.recuperacao import IndiceRecuperacao
from src.utils.cliente_ollama import ClienteOllama, ErroOllama
from src.utils.memoria import MemoriaInteracao
from src.utils.prompts import (
    PERGUNTAS_POR_MUDRA,
    SYSTEM_PROMPT_BUDA,
    TEMPLATES_FALLBACK,
    montar_prompt_livre,
    montar_prompt_usuario,
)

# Configuração do sistema de logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Estado global do servidor (modelo e tokenizador carregados na inicialização)
# =============================================================================
estado = {
    "modelo": None,
    "tokenizador": None,
    "dispositivo": None,
    "config_geracao": None,
    "nome_modelo": None,
    "indice": None,        # IndiceRecuperacao (RAG); None se não disponível
    "limiar_rag": 0.35,    # score mínimo de similaridade para confiar na recuperação
    "ollama": None,        # ClienteOllama para reescrita contextual; None se desativado
    "memoria": None,       # MemoriaInteracao (anti-repetição, RAM)
}


# =============================================================================
# Modelos Pydantic para validação de entrada e saída da API
# =============================================================================

class GerarRequisicao(BaseModel):
    """Corpo da requisição para geração de texto."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Texto inicial para a geração. O modelo continuará a partir daqui.",
        examples=["O Caminho Óctuplo consiste em"],
    )
    max_novos_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=1000,
        description="Máximo de tokens a gerar (padrão: valor do config_treino.yml)",
    )
    temperatura: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=2.0,
        description="Controla a criatividade: 0.1=focado, 1.5=criativo (padrão: 0.7)",
    )
    top_p: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=1.0,
        description="Nucleus sampling: probabilidade cumulativa máxima (padrão: 0.9)",
    )

    @field_validator("prompt")
    @classmethod
    def prompt_nao_vazio(cls, v: str) -> str:
        """Garante que o prompt não seja apenas espaços em branco."""
        if not v.strip():
            raise ValueError("O prompt não pode ser composto apenas de espaços em branco.")
        return v.strip()


class GerarResposta(BaseModel):
    """Corpo da resposta da geração de texto."""

    texto_gerado: str = Field(description="Texto gerado pelo modelo a partir do prompt.")
    tokens_gerados: int = Field(description="Número de tokens gerados.")
    tempo_segundos: float = Field(description="Tempo de geração em segundos.")
    modelo: str = Field(description="Nome do modelo utilizado.")


class PerguntarRequisicao(BaseModel):
    """Corpo da requisição para o endpoint de recuperação semântica (RAG)."""

    pergunta: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Pergunta do usuário. Será comparada semanticamente às perguntas do dataset.",
        examples=["What does Nirvana mean?"],
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Quantas alternativas próximas retornar além da melhor resposta.",
    )
    contexto: Optional["Contexto"] = Field(
        default=None,
        description="Sinais de percepção do robô. Se presente, a resposta curada é "
                    "reescrita pelo Ollama com a persona do Buda condicionada ao contexto.",
    )

    @field_validator("pergunta")
    @classmethod
    def pergunta_nao_vazia(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("A pergunta não pode ser composta apenas de espaços em branco.")
        return v.strip()


class Alternativa(BaseModel):
    """Um par Q&A recuperado, com seu score de similaridade."""

    pergunta: str = Field(description="Pergunta do dataset que casou com a consulta.")
    resposta: str = Field(description="Resposta curada correspondente.")
    score: float = Field(description="Similaridade de cosseno com a consulta (0 a 1).")


class PerguntarResposta(BaseModel):
    """Corpo da resposta do endpoint /perguntar."""

    resposta: str = Field(description="Resposta curada mais relevante (ou aviso se nada casou bem).")
    score: float = Field(description="Score de similaridade da melhor correspondência.")
    pergunta_correspondente: str = Field(description="Pergunta do dataset que originou a resposta.")
    confiavel: bool = Field(description="True se o score ficou acima do limiar configurado.")
    fonte: Optional[str] = Field(
        default=None,
        description="Origem do texto quando há contexto: 'rag+ollama' ou 'rag_verbatim'.",
    )
    alternativas: list[Alternativa] = Field(description="Outras correspondências próximas, para conferência.")


class EmocaoContexto(BaseModel):
    """Expressão facial aparente detectada pelo robô (não é emoção real)."""

    label: str = Field(description="positive_expression | negative_expression | neutral_expression")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class MudraContexto(BaseModel):
    """Mudra detectado pelo classificador visual."""

    label: str = Field(description="Uma das 10 classes de mudra (ex.: 'Dhyana').")
    probability: float = Field(default=0.0, ge=0.0, le=1.0)


class Contexto(BaseModel):
    """Sinais de percepção do robô que condicionam a resposta."""

    trigger: str = Field(default="gaze", description="'gaze' (atenção sustentada), 'mudra' ou 'voice'.")
    attention_state: Optional[str] = Field(default=None, description="Estado de atenção (ex.: 'ATTENDING').")
    gaze_duration: float = Field(default=0.0, ge=0.0, description="Segundos de olhar sustentado.")
    emotion: Optional[EmocaoContexto] = None
    mudra: Optional[MudraContexto] = None
    interaction_count: int = Field(default=0, ge=0)
    session_id: str = Field(default="exhibit")
    historico: Optional[list[dict]] = Field(
        default=None,
        description="Turnos anteriores da conversa por voz: [{role: visitor|buddha, text}].",
    )


class InteragirResposta(BaseModel):
    """Corpo da resposta do endpoint /interagir."""

    texto: str = Field(description="Fala do robô (inglês, 1-2 frases).")
    fonte: str = Field(description="'rag+ollama', 'rag_verbatim' ou 'template'.")
    pergunta_rag: str = Field(description="Query usada na recuperação semântica.")
    score: Optional[float] = Field(default=None, description="Score da melhor correspondência RAG.")
    tema: Optional[str] = Field(default=None, description="Tema de reflexão usado (trigger 'gaze').")


class RespostaSaude(BaseModel):
    """Corpo da resposta do endpoint de saúde."""

    status: str
    modelo: str
    dispositivo: str
    rag_ativo: bool = Field(description="Indica se o endpoint /perguntar (recuperação) está disponível.")
    ollama_ativo: bool = Field(default=False, description="Indica se o Ollama respondeu ao último healthcheck.")


# Resolve a referência adiantada Optional["Contexto"] em PerguntarRequisicao
# (Contexto é definido depois de PerguntarRequisicao neste módulo).
PerguntarRequisicao.model_rebuild()


# =============================================================================
# Inicialização e encerramento do servidor
# =============================================================================

@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """
    Gerencia o ciclo de vida do servidor:
    - Na inicialização: carrega o modelo e o tokenizador.
    - No encerramento: libera os recursos.
    """
    # --- Inicialização ---
    nome_modelo = os.environ.get("NOME_MODELO", "meu_modelo")
    caminho_config = os.environ.get("CAMINHO_CONFIG", "/app/config/config_treino.yml")
    diretorio_modelos = os.environ.get("DIRETORIO_MODELOS", "/modelos")

    caminho_modelo = str(Path(diretorio_modelos) / nome_modelo)

    config = carregar_config(caminho_config)
    dispositivo = obter_dispositivo()
    dtype = obter_dtype(dispositivo)

    # O gpt2 treinado é OPCIONAL: alimenta apenas o /gerar. O fluxo do robô do
    # Buda (RAG + /interagir + /perguntar) funciona sem ele.
    if Path(caminho_modelo).exists():
        logger.info(f"Carregando modelo '{nome_modelo}' de: {caminho_modelo}")
        tokenizador = carregar_tokenizador(caminho_modelo)
        modelo = carregar_modelo_base(caminho_modelo, dispositivo, dtype)
        modelo.eval()  # Modo de avaliação — desabilita dropout
        estado["modelo"] = modelo
        estado["tokenizador"] = tokenizador
    else:
        logger.warning(
            f"Modelo gpt2 não encontrado em '{caminho_modelo}'; o endpoint /gerar ficará "
            "indisponível (RAG, /perguntar e /interagir seguem normais). Para habilitá-lo, "
            f"treine com: docker compose run --rm -e NOME_MODELO={nome_modelo} treinamento "
            f"python src/treinar.py --dados /dados/<arquivo>.jsonl --nome {nome_modelo} "
            "--config /app/config/config_treino.yml"
        )

    estado["dispositivo"] = dispositivo
    estado["config_geracao"] = obter_valor(config, "geracao", padrao={})
    estado["nome_modelo"] = nome_modelo

    # --- Índice de recuperação semântica (RAG), opcional ---
    # Se houver um arquivo de dados configurado, monta o índice para o endpoint
    # /perguntar. Falhas aqui não impedem o servidor de subir (o /gerar continua
    # funcionando); apenas o /perguntar fica indisponível.
    caminho_dados = os.environ.get("CAMINHO_DADOS")
    limiar = os.environ.get("LIMIAR_RAG")
    if limiar:
        try:
            estado["limiar_rag"] = float(limiar)
        except ValueError:
            logger.warning(f"LIMIAR_RAG inválido ('{limiar}'); usando padrão {estado['limiar_rag']}.")

    if caminho_dados:
        try:
            pares = carregar_pares_qa(caminho_dados)
            # Corpus extra opcional (ex.: mudras_en.jsonl), concatenado ao principal.
            caminho_extra = os.environ.get("CAMINHO_DADOS_EXTRA")
            if caminho_extra:
                try:
                    extras = carregar_pares_qa(caminho_extra)
                    pares = pares + extras
                    logger.info(f"Corpus extra: {len(extras)} pares de '{caminho_extra}'.")
                except Exception as e:
                    logger.warning(f"Não foi possível carregar CAMINHO_DADOS_EXTRA: {e}")
            estado["indice"] = IndiceRecuperacao(pares, dispositivo=str(dispositivo))
            logger.info(f"RAG ativo: {len(pares)} pares indexados (limiar={estado['limiar_rag']}).")
        except Exception as e:
            logger.warning(f"Não foi possível montar o índice de recuperação (/perguntar indisponível): {e}")
    else:
        logger.info("CAMINHO_DADOS não definido; endpoint /perguntar (RAG) desativado.")

    # --- Reescrita contextual via Ollama + memória anti-repetição ---
    estado["ollama"] = ClienteOllama()
    estado["memoria"] = MemoriaInteracao()
    if await estado["ollama"].disponivel():
        logger.info(
            f"Ollama disponível em {estado['ollama'].base_url} (modelo {estado['ollama'].modelo})."
        )
        # Warmup: força o carregamento do modelo na VRAM agora, para a primeira
        # interação real não pagar o cold start (que pode estourar o timeout).
        try:
            await estado["ollama"].reescrever("Reply with one word.", "Hello.", max_tokens=5)
            logger.info("Modelo Ollama aquecido (residente na VRAM).")
        except ErroOllama as e:
            logger.warning(f"Warmup do Ollama falhou (segue com fallback na 1ª chamada): {e}")
    else:
        logger.warning(
            f"Ollama indisponível em {estado['ollama'].base_url}; "
            "/interagir usará fallbacks (verbatim/template)."
        )

    logger.info(
        f"Servidor pronto em {dispositivo} "
        f"(gpt2={'ok' if estado['modelo'] is not None else 'ausente'}, "
        f"rag={'ok' if estado['indice'] is not None else 'ausente'})."
    )

    yield  # Servidor em execução

    # --- Encerramento ---
    logger.info("Encerrando servidor e liberando recursos...")
    if estado["ollama"] is not None:
        await estado["ollama"].fechar()
    estado["modelo"] = None
    estado["tokenizador"] = None
    estado["indice"] = None
    estado["ollama"] = None
    estado["memoria"] = None


# =============================================================================
# Criação da aplicação FastAPI
# =============================================================================

app = FastAPI(
    title="Small Language Model — API de Inferência",
    description=(
        "API REST para geração de texto usando modelos de linguagem treinados "
        "em domínios específicos (budismo, agricultura, etc.).\n\n"
        "Use o endpoint `/gerar` para gerar texto a partir de um prompt."
    ),
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


# =============================================================================
# Endpoints da API
# =============================================================================

@app.get(
    "/saude",
    response_model=RespostaSaude,
    summary="Verifica a saúde do servidor",
    tags=["Sistema"],
)
async def verificar_saude():
    """
    Retorna o status do servidor e informações sobre o modelo carregado.
    Use este endpoint para confirmar que o servidor está funcionando.
    """
    # O servidor é saudável se AO MENOS um caminho de resposta está de pé:
    # gpt2 (/gerar) ou índice RAG (/perguntar e /interagir).
    if estado["modelo"] is None and estado["indice"] is None:
        raise HTTPException(status_code=503, detail="Nem o modelo nem o índice RAG foram carregados.")

    ollama_ativo = False
    if estado["ollama"] is not None:
        ollama_ativo = await estado["ollama"].disponivel()

    nome = estado["nome_modelo"] or "?"
    if estado["modelo"] is None:
        nome = f"{nome} (gpt2 desativado)"

    return RespostaSaude(
        status="ok",
        modelo=nome,
        dispositivo=str(estado["dispositivo"]),
        rag_ativo=estado["indice"] is not None,
        ollama_ativo=ollama_ativo,
    )


# =============================================================================
# Reescrita contextual (persona do Buda via Ollama, com fallbacks em cascata)
# =============================================================================

def _primeiras_frases(texto: str, n: int = 2) -> str:
    """Trunca o texto nas primeiras n frases (fallback verbatim falável)."""
    import re

    frases = re.split(r"(?<=[.!?])\s+", texto.strip())
    return " ".join(frases[:n]).strip()


def _fallback_template(trigger: str, memoria: MemoriaInteracao) -> str:
    """Escolhe um template fixo do gatilho, evitando os usados recentemente."""
    import random

    opcoes = TEMPLATES_FALLBACK.get(trigger, TEMPLATES_FALLBACK["gaze"])
    recentes = set(memoria.recentes(f"template:{trigger}"))
    candidatas = [t for t in opcoes if t not in recentes] or opcoes
    escolha = random.choice(candidatas)
    memoria.registrar(f"template:{trigger}", escolha)
    return escolha


# Pergunta do visitante que se refere ao gesto que ele mesmo mostra ("what is
# this mudra?", "what am I doing?", "this hand sign"). Quando casa E há um mudra
# detectado no contexto, a busca RAG é ancorada no mudra em vez de casar o texto
# por acaso.
_PADRAO_GESTO = re.compile(
    r"\b(mudra|gesture|hand|sign|pose|posture|position|finger)s?\b"
    r"|\bthis\b"
    r"|\bwhat\s+am\s+i\b",
    re.IGNORECASE,
)


def _pergunta_sobre_gesto(texto: Optional[str]) -> bool:
    """True se a fala do visitante se refere ao gesto/mudra que ele está fazendo."""
    return bool(_PADRAO_GESTO.search(texto or ""))


async def responder_com_contexto(
    pergunta_rag: str,
    contexto: "Contexto",
    pergunta_visitante: Optional[str] = None,
) -> tuple[str, str, Optional[float]]:
    """
    Recupera a passagem curada mais próxima de `pergunta_rag` e a reescreve via
    Ollama com a persona do Buda condicionada ao contexto. Cascata de fallbacks:

        rag+ollama -> rag_verbatim (Ollama falhou) -> template (RAG abaixo do limiar)

    Retorna (texto, fonte, score). Usada pelo /interagir e pelo /perguntar
    quando a requisição traz `contexto`.
    """
    memoria: MemoriaInteracao = estado["memoria"]
    ollama: ClienteOllama = estado["ollama"]
    emocao = contexto.emotion.label if contexto.emotion else None

    # Voz: se o visitante pergunta sobre "este mudra/gesto" e há um mudra
    # detectado, ancorar a busca no mudra mostrado — senão o texto ("what is this
    # mudra?", sem o nome) casa por acaso (respondeu Namaskar vendo Abhaya).
    ancorou_no_mudra = (
        pergunta_visitante is not None
        and contexto.mudra is not None
        and contexto.mudra.label in PERGUNTAS_POR_MUDRA
        and _pergunta_sobre_gesto(pergunta_visitante)
    )
    if ancorou_no_mudra:
        pergunta_rag = PERGUNTAS_POR_MUDRA[contexto.mudra.label]

    if contexto.mudra and (ancorou_no_mudra or contexto.trigger == "mudra"):
        chave = f"mudra:{contexto.mudra.label}"
    else:
        chave = contexto.trigger

    passagem, score = None, None
    if estado["indice"] is not None:
        resultados = estado["indice"].buscar(pergunta_rag, top_k=3)
        melhor = resultados[0]
        score = round(melhor["score"], 4)
        if melhor["score"] >= estado["limiar_rag"]:
            passagem = melhor["resposta"]

    # RAG não casou. No fluxo de VOZ (pergunta livre do visitante, ou follow-up
    # como "yes"), gerar reflexão livre com a persona + histórico, em vez de um
    # template genérico de "não entendi". Nos gatilhos proativos, cai no template.
    if passagem is None:
        if pergunta_visitante:
            try:
                prompt = montar_prompt_livre(pergunta_visitante, contexto.historico, emocao)
                texto = await ollama.reescrever(SYSTEM_PROMPT_BUDA, prompt)
                memoria.registrar(chave, texto)
                return texto, "ollama_livre", score
            except ErroOllama as e:
                logger.warning(f"Geração livre falhou ({e}); usando template.")
        return _fallback_template(contexto.trigger, memoria), "template", score

    try:
        prompt_usuario = montar_prompt_usuario(
            contexto=contexto.model_dump(),
            passagem=passagem,
            evitar=memoria.recentes(chave),
            pergunta_visitante=pergunta_visitante,
            historico=contexto.historico,
        )
        texto = await ollama.reescrever(SYSTEM_PROMPT_BUDA, prompt_usuario)
        fonte = "rag+ollama"
    except ErroOllama as e:
        logger.warning(f"Reescrita Ollama falhou ({e}); usando resposta curada verbatim.")
        texto = _primeiras_frases(passagem)
        fonte = "rag_verbatim"

    memoria.registrar(chave, texto)
    return texto, fonte, score


@app.post(
    "/interagir",
    response_model=InteragirResposta,
    summary="Fala proativa do robô condicionada ao contexto (atenção/emoção/mudra)",
    tags=["Inferência"],
)
async def interagir(contexto: Contexto):
    """
    Gera a fala espontânea do robô do Buda a partir dos sinais de percepção:

    - `trigger="mudra"`: recupera o significado do mudra detectado e o comenta.
    - `trigger="gaze"`: rotaciona temas de reflexão para a fala variar.

    A passagem curada do RAG é reescrita pelo Ollama com a persona do Buda,
    adaptando o tom à expressão aparente do visitante. Fallbacks garantem uma
    resposta mesmo com Ollama ou RAG indisponíveis.
    """
    if estado["memoria"] is None:
        raise HTTPException(status_code=503, detail="Servidor não inicializado.")

    # Defesa em profundidade: o orquestrador já filtra (prob >= 0.6, 3 detecções
    # consecutivas, classes fixas), mas o serviço não confia no chamador. Mudra
    # desconhecido ou com probabilidade baixa é REBAIXADO para reflexão (gaze)
    # em vez de arriscar falar do mudra errado — o robô nunca fica em silêncio.
    prob_minima = float(os.environ.get("MUDRA_PROB_MINIMA", "0.5"))
    if contexto.trigger == "mudra" and contexto.mudra is not None:
        if contexto.mudra.label not in PERGUNTAS_POR_MUDRA:
            logger.warning(
                f"Mudra desconhecido '{contexto.mudra.label}'; rebaixando para reflexão."
            )
            contexto.trigger, contexto.mudra = "gaze", None
        elif contexto.mudra.probability < prob_minima:
            logger.warning(
                f"Mudra '{contexto.mudra.label}' com probabilidade "
                f"{contexto.mudra.probability:.2f} < {prob_minima}; rebaixando para reflexão."
            )
            contexto.trigger, contexto.mudra = "gaze", None

    tema = None
    if contexto.trigger == "mudra" and contexto.mudra:
        pergunta_rag = PERGUNTAS_POR_MUDRA[contexto.mudra.label]
    else:
        tema = estado["memoria"].proximo_tema()
        pergunta_rag = tema

    try:
        inicio = time.time()
        texto, fonte, score = await responder_com_contexto(pergunta_rag, contexto)
        logger.info(
            f"/interagir trigger={contexto.trigger} fonte={fonte} score={score} "
            f"em {round(time.time() - inicio, 2)}s | '{texto[:60]}'"
        )
        return InteragirResposta(
            texto=texto, fonte=fonte, pergunta_rag=pergunta_rag, score=score, tema=tema
        )
    except Exception as e:
        logger.error(f"Erro no /interagir: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na interação: {str(e)}")


@app.post(
    "/gerar",
    response_model=GerarResposta,
    summary="Gera texto a partir de um prompt",
    tags=["Inferência"],
)
async def gerar(requisicao: GerarRequisicao):
    """
    Gera texto a partir do prompt fornecido usando o modelo treinado.

    **Parâmetros opcionais** (se não fornecidos, usa os valores do `config_treino.yml`):
    - `max_novos_tokens`: Máximo de tokens a gerar (1–1000)
    - `temperatura`: Criatividade da geração (0.1–2.0)
    - `top_p`: Nucleus sampling (0.1–1.0)

    **Exemplo de uso:**
    ```json
    {
        "prompt": "A meditação budista consiste em",
        "max_novos_tokens": 150,
        "temperatura": 0.7
    }
    ```
    """
    if estado["modelo"] is None:
        raise HTTPException(status_code=503, detail="Modelo não disponível.")

    # Mescla as configurações padrão com os parâmetros da requisição
    config_geracao = dict(estado["config_geracao"])
    if requisicao.max_novos_tokens is not None:
        config_geracao["max_novos_tokens"] = requisicao.max_novos_tokens
    if requisicao.temperatura is not None:
        config_geracao["temperatura"] = requisicao.temperatura
    if requisicao.top_p is not None:
        config_geracao["top_p"] = requisicao.top_p

    try:
        inicio = time.time()
        texto_gerado, num_tokens = gerar_texto(
            modelo=estado["modelo"],
            tokenizador=estado["tokenizador"],
            prompt=requisicao.prompt,
            dispositivo=estado["dispositivo"],
            config_geracao=config_geracao,
        )
        tempo = round(time.time() - inicio, 2)

        logger.info(f"Gerados {num_tokens} tokens em {tempo}s | Prompt: '{requisicao.prompt[:50]}...'")

        return GerarResposta(
            texto_gerado=texto_gerado,
            tokens_gerados=num_tokens,
            tempo_segundos=tempo,
            modelo=estado["nome_modelo"],
        )

    except Exception as e:
        logger.error(f"Erro na geração: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na geração de texto: {str(e)}")


@app.post(
    "/perguntar",
    response_model=PerguntarResposta,
    summary="Responde a partir do dataset curado (recuperação semântica / RAG)",
    tags=["Inferência"],
)
async def perguntar(requisicao: PerguntarRequisicao):
    """
    Responde a uma pergunta recuperando o par Q&A mais semelhante do dataset.

    Diferente do `/gerar`, a resposta NÃO é inventada pelo modelo: ela vem
    diretamente dos dados curados, sendo factualmente correta por construção.
    Útil quando a precisão importa mais que a fluência criativa.

    Se nenhuma entrada do dataset for semanticamente próxima o suficiente
    (score abaixo do limiar), `confiavel` será `false` e a resposta será um aviso.

    **Exemplo de uso:**
    ```json
    {"pergunta": "What does Nirvana mean?", "top_k": 3}
    ```
    """
    if estado["indice"] is None:
        raise HTTPException(
            status_code=503,
            detail="Recuperação (RAG) indisponível: índice não foi carregado. "
                   "Defina CAMINHO_DADOS e reinicie o servidor.",
        )

    try:
        inicio = time.time()
        resultados = estado["indice"].buscar(requisicao.pergunta, top_k=requisicao.top_k)
        tempo = round(time.time() - inicio, 3)

        melhor = resultados[0]
        confiavel = melhor["score"] >= estado["limiar_rag"]
        fonte = None

        if requisicao.contexto is not None and estado["memoria"] is not None:
            # Fluxo do robô (voz): responder_com_contexto decide sozinho a fonte —
            # casa no RAG => reescrita com persona (rag+ollama); NÃO casa (ex.: "yes"
            # ou pergunta fora do corpus) => geração livre com persona + histórico
            # (ollama_livre); Ollama fora do ar => verbatim ou template.
            contexto = requisicao.contexto
            if not contexto.trigger:
                contexto.trigger = "voice"
            resposta_final, fonte, _ = await responder_com_contexto(
                pergunta_rag=requisicao.pergunta,
                contexto=contexto,
                pergunta_visitante=requisicao.pergunta,
            )
        elif confiavel:
            resposta_final = melhor["resposta"]
        else:
            resposta_final = (
                "Não encontrei nada suficientemente próximo na minha base de conhecimento "
                "para responder com confiança a essa pergunta."
            )

        logger.info(
            f"/perguntar score={melhor['score']:.3f} confiavel={confiavel} "
            f"em {tempo}s | '{requisicao.pergunta[:50]}'"
        )

        return PerguntarResposta(
            resposta=resposta_final,
            score=round(melhor["score"], 4),
            pergunta_correspondente=melhor["pergunta"],
            confiavel=confiavel,
            fonte=fonte,
            alternativas=[
                Alternativa(pergunta=r["pergunta"], resposta=r["resposta"], score=round(r["score"], 4))
                for r in resultados
            ],
        )

    except Exception as e:
        logger.error(f"Erro na recuperação: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na recuperação: {str(e)}")


# =============================================================================
# Ponto de entrada (execução direta)
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    porta = int(os.environ.get("PORTA", 8000))
    logger.info(f"Iniciando servidor na porta {porta}...")

    uvicorn.run(
        "src.servidor:app",
        host="0.0.0.0",
        port=porta,
        reload=False,
        log_level="info",
    )
