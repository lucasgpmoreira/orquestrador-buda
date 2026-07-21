# =============================================================================
# utils/dados.py — Carregador e Pré-processador de Dados JSONL
# =============================================================================
# Responsável por ler o arquivo de entrada (.jsonl) e converter cada entrada
# em texto formatado pronto para o treinamento do modelo de linguagem.
#
# Formato suportado do arquivo JSONL (uma entrada por linha):
#
#   Tipo "texto" — parágrafos, artigos, documentos:
#     {"tipo": "texto", "conteudo": "O Budismo surgiu na Índia antiga..."}
#
#   Tipo "qa" — pares de pergunta e resposta:
#     {"tipo": "qa", "pergunta": "O que é o Caminho Óctuplo?", "resposta": "É..."}
#
# =============================================================================

import json
import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


# Rótulos usados para formatar pares Q&A, por idioma.
# A chave é o código do idioma; o valor é a dupla (rótulo da pergunta, rótulo da resposta).
# O mesmo rótulo deve ser usado no PROMPT de inferência para casar com o que o modelo viu no treino.
ROTULOS_QA = {
    "pt": ("Pergunta", "Resposta"),
    "en": ("Question", "Answer"),
}


def _obter_campo(entrada: dict, *nomes: str) -> str:
    """
    Retorna o valor do primeiro campo encontrado e preenchido entre os nomes dados.

    Permite que o mesmo campo seja escrito em português ou inglês (por exemplo,
    'pergunta' ou 'question'). Retorna string vazia se nenhum estiver presente.
    """
    for nome in nomes:
        valor = entrada.get(nome)
        if valor and str(valor).strip():
            return str(valor).strip()
    return ""


def _converter_entrada_para_texto(entrada: dict, idioma: str = "pt") -> str:
    """
    Converte uma entrada do JSONL em texto formatado para treinamento.

    - tipo 'texto': retorna o conteúdo diretamente seguido do token de fim de texto.
    - tipo 'qa': formata como "<rótulo pergunta>: ...\n<rótulo resposta>: ..." seguido
      do token de fim de texto. Os rótulos dependem do idioma (ver ROTULOS_QA).

    Args:
        entrada: Dicionário com os campos da entrada JSONL.
        idioma: Idioma padrão dos rótulos Q&A ('pt' ou 'en'). Uma entrada pode
            sobrescrever esse padrão incluindo o campo opcional "idioma".

    Returns:
        String de texto formatada para treinamento.

    Raises:
        ValueError: Se o tipo for desconhecido ou campos obrigatórios estiverem ausentes.
    """
    tipo = entrada.get("tipo", "").strip().lower()

    if tipo in ("texto", "text"):
        # Aceita 'conteudo' (pt) ou 'content' (en).
        conteudo = _obter_campo(entrada, "conteudo", "content")
        if not conteudo:
            raise ValueError("Entrada do tipo 'texto' deve ter o campo 'conteudo' (ou 'content') preenchido.")
        return f"{conteudo}<|endoftext|>"

    elif tipo == "qa":
        # Aceita 'pergunta'/'resposta' (pt) ou 'question'/'answer' (en).
        pergunta = _obter_campo(entrada, "pergunta", "question")
        resposta = _obter_campo(entrada, "resposta", "answer")
        if not pergunta or not resposta:
            raise ValueError(
                "Entrada do tipo 'qa' deve ter os campos 'pergunta'/'resposta' "
                "(ou 'question'/'answer') preenchidos."
            )
        # O idioma da própria entrada (se presente) tem prioridade sobre o padrão do arquivo.
        idioma_entrada = (entrada.get("idioma") or idioma).strip().lower()
        rotulo_pergunta, rotulo_resposta = ROTULOS_QA.get(idioma_entrada, ROTULOS_QA["pt"])
        return f"{rotulo_pergunta}: {pergunta}\n{rotulo_resposta}: {resposta}<|endoftext|>"

    else:
        raise ValueError(
            f"Tipo desconhecido: '{tipo}'. Use 'texto' ou 'qa'."
        )


def carregar_dados(caminho_arquivo: str, idioma: str = "pt") -> List[str]:
    """
    Lê o arquivo JSONL e retorna uma lista de textos prontos para treinamento.

    Cada linha do arquivo deve ser um objeto JSON válido com o campo "tipo".
    Linhas em branco e linhas começando com '#' são ignoradas.

    Args:
        caminho_arquivo: Caminho para o arquivo .jsonl de dados.
        idioma: Idioma padrão dos rótulos Q&A ('pt' ou 'en'). Cada entrada pode
            sobrescrever esse padrão com o campo opcional "idioma".

    Returns:
        Lista de strings de texto formatadas para treinamento.

    Raises:
        FileNotFoundError: Se o arquivo não existir.
        ValueError: Se o arquivo não tiver entradas válidas.
    """
    caminho = Path(caminho_arquivo)

    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {caminho_arquivo}")

    textos = []
    erros = 0
    total_linhas = 0

    logger.info(f"Carregando dados de: {caminho_arquivo}")

    with open(caminho, encoding="utf-8") as arquivo:
        for numero_linha, linha in enumerate(arquivo, start=1):
            linha = linha.strip()

            # Ignora linhas em branco e comentários
            if not linha or linha.startswith("#"):
                continue

            total_linhas += 1

            try:
                entrada = json.loads(linha)
                texto = _converter_entrada_para_texto(entrada, idioma)
                textos.append(texto)
            except json.JSONDecodeError as e:
                logger.warning(f"Linha {numero_linha}: JSON inválido — {e}")
                erros += 1
            except ValueError as e:
                logger.warning(f"Linha {numero_linha}: {e}")
                erros += 1

    if not textos:
        raise ValueError(
            f"Nenhuma entrada válida encontrada em '{caminho_arquivo}'. "
            "Verifique o formato do arquivo (esperado: JSONL com campos 'tipo', 'conteudo' ou 'pergunta'+'resposta')."
        )

    logger.info(f"Carregadas {len(textos)} entradas válidas de {total_linhas} linhas ({erros} erros ignorados).")
    return textos


def carregar_pares_qa(caminho_arquivo: str) -> List[dict]:
    """
    Lê o arquivo JSONL e retorna os pares Q&A "crus" (pergunta e resposta originais),
    sem a formatação de treino. Usado pela recuperação semântica (RAG).

    Apenas entradas do tipo 'qa' são incluídas; entradas do tipo 'texto' são ignoradas
    porque não têm uma pergunta associada para indexar.

    Args:
        caminho_arquivo: Caminho para o arquivo .jsonl de dados.

    Returns:
        Lista de dicionários no formato {"pergunta": ..., "resposta": ...}.

    Raises:
        FileNotFoundError: Se o arquivo não existir.
    """
    caminho = Path(caminho_arquivo)
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {caminho_arquivo}")

    pares = []
    with open(caminho, encoding="utf-8") as arquivo:
        for numero_linha, linha in enumerate(arquivo, start=1):
            linha = linha.strip()
            if not linha or linha.startswith("#"):
                continue
            try:
                entrada = json.loads(linha)
            except json.JSONDecodeError as e:
                logger.warning(f"Linha {numero_linha}: JSON inválido — {e}")
                continue

            if entrada.get("tipo", "").strip().lower() != "qa":
                continue

            pergunta = _obter_campo(entrada, "pergunta", "question")
            resposta = _obter_campo(entrada, "resposta", "answer")
            if pergunta and resposta:
                pares.append({"pergunta": pergunta, "resposta": resposta})

    logger.info(f"Carregados {len(pares)} pares Q&A de '{caminho_arquivo}' para recuperação.")
    return pares


def exibir_resumo_dados(textos: List[str]) -> None:
    """
    Exibe um resumo estatístico dos dados carregados (útil para depuração).

    Args:
        textos: Lista de textos de treinamento.
    """
    if not textos:
        logger.info("Nenhum dado para resumir.")
        return

    total_chars = sum(len(t) for t in textos)
    media_chars = total_chars / len(textos)
    max_chars = max(len(t) for t in textos)
    min_chars = min(len(t) for t in textos)

    print("\n" + "=" * 50)
    print("  RESUMO DOS DADOS")
    print("=" * 50)
    print(f"  Total de entradas : {len(textos)}")
    print(f"  Caracteres totais : {total_chars:,}")
    print(f"  Média por entrada : {media_chars:.0f} caracteres")
    print(f"  Maior entrada     : {max_chars} caracteres")
    print(f"  Menor entrada     : {min_chars} caracteres")
    print("=" * 50 + "\n")
