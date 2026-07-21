# =============================================================================
# utils/recuperacao.py — Recuperação Semântica (RAG)
# =============================================================================
# Constrói um índice de embeddings sobre as PERGUNTAS do dataset e, dada uma
# consulta do usuário, encontra os pares Q&A mais semelhantes por similaridade
# de cosseno. A resposta devolvida vem diretamente do dataset curado, o que a
# torna factualmente correta por construção (ao contrário do texto gerado pelo
# modelo pequeno, que tende a alucinar).
#
# Modelo de embeddings padrão: all-MiniLM-L6-v2 (~80 MB, rápido, bom em inglês).
# =============================================================================

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MODELO_EMBEDDINGS_PADRAO = "sentence-transformers/all-MiniLM-L6-v2"


class IndiceRecuperacao:
    """
    Índice de embeddings para busca semântica sobre pares Q&A.

    Uso:
        indice = IndiceRecuperacao(pares, dispositivo="cuda")
        resultados = indice.buscar("What does Nirvana mean?", top_k=3)
    """

    def __init__(
        self,
        pares: List[Dict[str, str]],
        modelo_embeddings: str = MODELO_EMBEDDINGS_PADRAO,
        dispositivo: Optional[str] = None,
    ) -> None:
        """
        Args:
            pares: Lista de dicionários {"pergunta": ..., "resposta": ...}.
            modelo_embeddings: Nome do modelo SentenceTransformer a usar.
            dispositivo: "cuda" ou "cpu" (None deixa a biblioteca decidir).
        """
        from sentence_transformers import SentenceTransformer

        if not pares:
            raise ValueError("Não é possível construir o índice: nenhum par Q&A fornecido.")

        self.pares = pares
        self.perguntas = [p["pergunta"] for p in pares]

        logger.info(
            f"Carregando modelo de embeddings '{modelo_embeddings}' "
            f"e indexando {len(self.perguntas)} perguntas..."
        )
        self.modelo = SentenceTransformer(modelo_embeddings, device=dispositivo)

        # Embeddings normalizados → produto escalar equivale ao cosseno.
        self.embeddings = self.modelo.encode(
            self.perguntas,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        logger.info(f"Índice de recuperação pronto ({len(self.perguntas)} entradas).")

    def buscar(self, consulta: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retorna os top_k pares mais semelhantes à consulta, ordenados por score.

        Args:
            consulta: Texto da pergunta do usuário.
            top_k: Quantos resultados retornar.

        Returns:
            Lista de dicionários {"pergunta", "resposta", "score"}, do mais ao
            menos similar. O score é a similaridade de cosseno (0 a 1).
        """
        import numpy as np

        consulta_emb = self.modelo.encode(
            [consulta],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]

        scores = self.embeddings @ consulta_emb  # cosseno (embeddings normalizados)
        k = min(top_k, len(self.perguntas))
        indices = np.argsort(-scores)[:k]

        return [
            {
                "pergunta": self.perguntas[i],
                "resposta": self.pares[i]["resposta"],
                "score": float(scores[i]),
            }
            for i in indices
        ]
