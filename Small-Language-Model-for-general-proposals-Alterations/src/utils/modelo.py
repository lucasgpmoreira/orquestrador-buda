# =============================================================================
# utils/modelo.py — Utilitários de Modelo, LoRA e Detecção de Dispositivo
# =============================================================================
# Funções compartilhadas para carregar modelos, aplicar LoRA e detectar
# automaticamente se a execução será em GPU (CUDA) ou CPU.
# =============================================================================

import logging
from typing import Dict, Tuple, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def obter_dispositivo() -> torch.device:
    """
    Detecta automaticamente se uma GPU NVIDIA está disponível.

    Returns:
        torch.device("cuda") se GPU disponível, senão torch.device("cpu").
    """
    if torch.cuda.is_available():
        nome_gpu = torch.cuda.get_device_name(0)
        logger.info(f"GPU detectada: {nome_gpu}")
        return torch.device("cuda")

    logger.info("GPU não detectada. Usando CPU (o treinamento será mais lento).")
    return torch.device("cpu")


def obter_dtype(dispositivo: torch.device) -> torch.dtype:
    """
    Retorna o tipo de dado adequado para o dispositivo.

    - GPU (CUDA): float16 — mais rápido e usa menos memória
    - CPU: float32 — mais estável para operações em CPU

    Args:
        dispositivo: O dispositivo de execução (cuda ou cpu).

    Returns:
        torch.float16 para GPU, torch.float32 para CPU.
    """
    return torch.float16 if dispositivo.type == "cuda" else torch.float32


def carregar_tokenizador(nome_modelo: str) -> PreTrainedTokenizer:
    """
    Carrega o tokenizador do modelo e garante que o token de padding esteja definido.

    O GPT-2 não possui token de padding por padrão. Usamos o token de fim de texto
    como padding para compatibilidade com o DataCollator.

    Args:
        nome_modelo: Nome do modelo no HuggingFace Hub ou caminho local.

    Returns:
        Tokenizador configurado.
    """
    logger.info(f"Carregando tokenizador: {nome_modelo}")
    tokenizador = AutoTokenizer.from_pretrained(nome_modelo)

    # GPT-2 não tem pad_token por padrão — usa o eos_token como substituto
    if tokenizador.pad_token is None:
        tokenizador.pad_token = tokenizador.eos_token
        logger.info("pad_token definido como eos_token.")

    return tokenizador


def carregar_modelo_base(
    nome_modelo: str,
    dispositivo: torch.device,
    dtype: torch.dtype,
) -> PreTrainedModel:
    """
    Carrega o modelo base do HuggingFace (sem LoRA).

    Usado pelo servidor de inferência para carregar o modelo já fundido (pós-treinamento).

    Args:
        nome_modelo: Nome do modelo no HuggingFace Hub ou caminho local.
        dispositivo: Dispositivo de destino (cuda ou cpu).
        dtype: Tipo de dado (float16 ou float32).

    Returns:
        Modelo carregado e movido para o dispositivo.
    """
    logger.info(f"Carregando modelo base: {nome_modelo}")
    modelo = AutoModelForCausalLM.from_pretrained(
        nome_modelo,
        torch_dtype=dtype,
    )
    modelo = modelo.to(dispositivo)
    logger.info(f"Modelo carregado. Parâmetros totais: {sum(p.numel() for p in modelo.parameters()):,}")
    return modelo


def aplicar_lora(modelo: PreTrainedModel, config_lora: Dict[str, Any]) -> PreTrainedModel:
    """
    Aplica a configuração LoRA ao modelo para fine-tuning eficiente.

    LoRA congela os pesos originais e adiciona matrizes de baixo rank treináveis.
    Após o treinamento, os pesos LoRA podem ser fundidos de volta ao modelo base
    com model.merge_and_unload(), gerando um modelo padrão sem dependência de PEFT.

    Args:
        modelo: Modelo base carregado.
        config_lora: Dicionário com as configurações do LoRA (do config_treino.yml).

    Returns:
        Modelo com LoRA aplicado, pronto para treinamento.
    """
    from peft import LoraConfig, get_peft_model, TaskType

    logger.info("Aplicando LoRA ao modelo...")

    configuracao_lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config_lora.get("r", 16),
        lora_alpha=config_lora.get("lora_alpha", 32),
        target_modules=config_lora.get("target_modules", ["c_attn", "c_proj"]),
        lora_dropout=config_lora.get("lora_dropout", 0.05),
        bias=config_lora.get("bias", "none"),
    )

    modelo_lora = get_peft_model(modelo, configuracao_lora)

    # Exibe o número de parâmetros treináveis vs totais
    params_treinaveis = sum(p.numel() for p in modelo_lora.parameters() if p.requires_grad)
    params_totais = sum(p.numel() for p in modelo_lora.parameters())
    percentual = 100 * params_treinaveis / params_totais

    logger.info(
        f"Parâmetros treináveis: {params_treinaveis:,} de {params_totais:,} "
        f"({percentual:.2f}%)"
    )

    return modelo_lora


def fundir_e_salvar(
    modelo_lora: PreTrainedModel,
    tokenizador: PreTrainedTokenizer,
    diretorio_saida: str,
) -> None:
    """
    Funde os pesos LoRA no modelo base e salva o modelo resultante.

    O modelo fundido é um modelo padrão (sem dependência da biblioteca PEFT),
    o que simplifica o deploy no servidor de inferência.

    Args:
        modelo_lora: Modelo com LoRA treinado.
        tokenizador: Tokenizador correspondente ao modelo.
        diretorio_saida: Caminho do diretório onde o modelo será salvo.
    """
    logger.info("Fundindo pesos LoRA no modelo base...")
    modelo_fundido = modelo_lora.merge_and_unload()

    logger.info(f"Salvando modelo fundido em: {diretorio_saida}")
    modelo_fundido.save_pretrained(diretorio_saida, safe_serialization=True)
    tokenizador.save_pretrained(diretorio_saida)

    logger.info("Modelo e tokenizador salvos com sucesso.")


def gerar_texto(
    modelo: PreTrainedModel,
    tokenizador: PreTrainedTokenizer,
    prompt: str,
    dispositivo: torch.device,
    config_geracao: Dict[str, Any],
) -> Tuple[str, int]:
    """
    Gera texto a partir de um prompt usando o modelo carregado.

    Args:
        modelo: Modelo de linguagem carregado.
        tokenizador: Tokenizador do modelo.
        prompt: Texto inicial para a geração.
        dispositivo: Dispositivo de execução.
        config_geracao: Dicionário com parâmetros de geração (do config_treino.yml).

    Returns:
        Tupla (texto_gerado, numero_de_tokens_gerados).
    """
    # Tokeniza o prompt de entrada
    entradas = tokenizador(prompt, return_tensors="pt").to(dispositivo)
    comprimento_entrada = entradas["input_ids"].shape[1]

    with torch.no_grad():
        saidas = modelo.generate(
            **entradas,
            max_new_tokens=config_geracao.get("max_novos_tokens", 200),
            temperature=config_geracao.get("temperatura", 0.7),
            top_p=config_geracao.get("top_p", 0.9),
            top_k=config_geracao.get("top_k", 50),
            repetition_penalty=config_geracao.get("repetition_penalty", 1.3),
            do_sample=config_geracao.get("do_sample", True),
            pad_token_id=tokenizador.eos_token_id,
        )

    # Decodifica apenas os tokens gerados (exclui o prompt original)
    tokens_novos = saidas[0][comprimento_entrada:]
    texto_gerado = tokenizador.decode(tokens_novos, skip_special_tokens=True)
    num_tokens = len(tokens_novos)

    return texto_gerado, num_tokens
