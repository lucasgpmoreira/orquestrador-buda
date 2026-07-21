# =============================================================================
# utils/config.py — Carregamento de Configurações YAML
# =============================================================================
# Carrega o arquivo config_treino.yml e expõe os valores como um dicionário.
# Valores podem ser sobrescritos via argumentos da linha de comando.
# =============================================================================

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

# Caminho padrão para o arquivo de configuração dentro do container
CAMINHO_CONFIG_PADRAO = "/app/config/config_treino.yml"


def carregar_config(caminho: str = CAMINHO_CONFIG_PADRAO) -> Dict[str, Any]:
    """
    Carrega o arquivo YAML de configuração.

    Args:
        caminho: Caminho para o arquivo .yml de configuração.

    Returns:
        Dicionário com todas as configurações.

    Raises:
        FileNotFoundError: Se o arquivo não existir.
    """
    caminho_path = Path(caminho)

    if not caminho_path.exists():
        raise FileNotFoundError(
            f"Arquivo de configuração não encontrado: {caminho}\n"
            "Verifique se o volume foi montado corretamente no docker-compose.yml."
        )

    with open(caminho_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info(f"Configuração carregada de: {caminho}")
    return config


def obter_valor(config: Dict[str, Any], *chaves: str, padrao: Any = None) -> Any:
    """
    Navega pelo dicionário de configuração usando uma sequência de chaves.

    Exemplo:
        obter_valor(config, "lora", "r", padrao=16)  # retorna config["lora"]["r"]

    Args:
        config: Dicionário de configuração.
        *chaves: Sequência de chaves para navegar no dicionário aninhado.
        padrao: Valor padrão se a chave não existir.

    Returns:
        O valor encontrado ou o padrão.
    """
    valor = config
    for chave in chaves:
        if isinstance(valor, dict) and chave in valor:
            valor = valor[chave]
        else:
            return padrao
    return valor
