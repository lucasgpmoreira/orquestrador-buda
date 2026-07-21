# =============================================================================
# treinar.py — Script Principal de Fine-Tuning
# =============================================================================
# Este script realiza o fine-tuning de um modelo GPT-2 em português usando
# LoRA (Low-Rank Adaptation) sobre um conjunto de dados fornecido em JSONL.
#
# Uso dentro do container Docker:
#   python src/treinar.py --dados /dados/meus_dados.jsonl --nome meu_dominio
#
# Uso direto (fora do Docker, para testes):
#   python src/treinar.py --dados dados/exemplo_budismo.jsonl \
#                         --nome budismo \
#                         --config config/config_treino.yml
#
# Argumentos:
#   --dados   (obrigatório) Caminho para o arquivo .jsonl de treinamento
#   --nome    Nome do modelo de saída (padrão: "meu_modelo")
#   --epocas  Número de épocas (sobrescreve o config YAML)
#   --batch   Tamanho do batch (sobrescreve o config YAML)
#   --config  Caminho para o arquivo de configuração YAML
# =============================================================================

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Adiciona o diretório pai ao path para permitir importações relativas
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import carregar_config, obter_valor
from src.utils.dados import carregar_dados, exibir_resumo_dados
from src.utils.modelo import (
    aplicar_lora,
    carregar_modelo_base,
    carregar_tokenizador,
    fundir_e_salvar,
    obter_dispositivo,
    obter_dtype,
)

# Configuração do sistema de logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def analisar_argumentos() -> argparse.Namespace:
    """Analisa os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Fine-tuning de LLM em português com LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python src/treinar.py --dados /dados/budismo.jsonl --nome budismo
  python src/treinar.py --dados /dados/agricultura.jsonl --nome agricultura --epocas 5
        """,
    )
    parser.add_argument(
        "--dados",
        type=str,
        required=True,
        help="Caminho para o arquivo .jsonl com os dados de treinamento (obrigatório)",
    )
    parser.add_argument(
        "--nome",
        type=str,
        default=None,
        help="Nome do modelo de saída (padrão: lido da variável de ambiente NOME_MODELO ou 'meu_modelo')",
    )
    parser.add_argument(
        "--epocas",
        type=int,
        default=None,
        help="Número de épocas de treinamento (sobrescreve o valor do config YAML)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Tamanho do batch por dispositivo (sobrescreve o valor do config YAML)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="/app/config/config_treino.yml",
        help="Caminho para o arquivo de configuração YAML (padrão: /app/config/config_treino.yml)",
    )
    parser.add_argument(
        "--idioma",
        type=str,
        default="pt",
        choices=["pt", "en"],
        help="Idioma dos rótulos Q&A: 'pt' usa Pergunta/Resposta, 'en' usa Question/Answer (padrão: pt). "
             "Use o MESMO formato no prompt de inferência.",
    )
    return parser.parse_args()


def preparar_dataset(textos, tokenizador, block_size: int):
    """
    Prepara o dataset de treinamento a partir de uma lista de textos.

    Os textos são concatenados com o token de fim de texto e divididos em
    blocos de tamanho fixo (block_size). Essa abordagem maximiza o aproveitamento
    dos dados e evita padding desnecessário.

    Args:
        textos: Lista de strings de texto formatadas.
        tokenizador: Tokenizador do modelo.
        block_size: Comprimento máximo de cada bloco em tokens.

    Returns:
        datasets.Dataset pronto para treinamento.
    """
    from datasets import Dataset

    logger.info(f"Tokenizando {len(textos)} textos com block_size={block_size}...")

    # Tokeniza todos os textos de uma vez
    tokenizacao = tokenizador(
        textos,
        truncation=False,
        padding=False,
        return_attention_mask=False,
    )

    # Concatena todos os IDs de tokens em uma única sequência longa
    todos_ids = []
    for ids in tokenizacao["input_ids"]:
        todos_ids.extend(ids)

    total_tokens = len(todos_ids)
    logger.info(f"Total de tokens: {total_tokens:,}")

    # Divide em blocos de tamanho fixo (descarta o restante no final)
    num_blocos = total_tokens // block_size
    if num_blocos == 0:
        raise ValueError(
            f"Dados insuficientes: apenas {total_tokens} tokens para block_size={block_size}. "
            "Adicione mais dados ou reduza o block_size no config_treino.yml."
        )

    blocos = []
    for i in range(num_blocos):
        inicio = i * block_size
        fim = inicio + block_size
        bloco_ids = todos_ids[inicio:fim]
        blocos.append({
            "input_ids": bloco_ids,
            "labels": bloco_ids.copy(),  # Para LM causal, labels = input_ids
        })

    logger.info(f"Dataset criado com {len(blocos)} blocos de {block_size} tokens.")
    return Dataset.from_list(blocos)


def executar_treinamento(args: argparse.Namespace) -> None:
    """
    Função principal que orquestra todo o processo de treinamento.

    Fluxo:
    1. Carrega configurações do YAML
    2. Detecta dispositivo (GPU/CPU)
    3. Carrega e valida os dados de treinamento
    4. Carrega o modelo base e aplica LoRA
    5. Treina o modelo
    6. Funde os pesos LoRA e salva o modelo final
    """
    from transformers import TrainingArguments, DataCollatorForLanguageModeling, Trainer

    inicio = time.time()

    # -------------------------------------------------------------------------
    # 1. Carrega configurações
    # -------------------------------------------------------------------------
    config = carregar_config(args.config)

    # Determina o nome do modelo (prioridade: arg CLI > env var > padrão)
    nome_modelo = args.nome or os.environ.get("NOME_MODELO", "meu_modelo")

    # Permite sobrescrever valores via linha de comando
    num_epocas = args.epocas or obter_valor(config, "treinamento", "num_train_epochs", padrao=3)
    batch_size = args.batch or obter_valor(config, "treinamento", "per_device_train_batch_size", padrao=4)

    nome_modelo_base = obter_valor(config, "modelo_base", padrao="pierreguillou/gpt2-small-portuguese")
    block_size = obter_valor(config, "treinamento", "block_size", padrao=512)
    diretorio_saida = str(Path(obter_valor(config, "treinamento", "output_dir", padrao="/modelos")) / nome_modelo)

    print("\n" + "=" * 60)
    print("  TREINAMENTO DO MODELO")
    print("=" * 60)
    print(f"  Modelo base    : {nome_modelo_base}")
    print(f"  Nome de saída  : {nome_modelo}")
    print(f"  Arquivo de dados: {args.dados}")
    print(f"  Épocas         : {num_epocas}")
    print(f"  Batch size     : {batch_size}")
    print(f"  Saída          : {diretorio_saida}")
    print("=" * 60 + "\n")

    # -------------------------------------------------------------------------
    # 2. Detecta dispositivo
    # -------------------------------------------------------------------------
    dispositivo = obter_dispositivo()
    dtype = obter_dtype(dispositivo)
    usar_fp16 = (dispositivo.type == "cuda")

    # -------------------------------------------------------------------------
    # 3. Carrega os dados de treinamento
    # -------------------------------------------------------------------------
    textos = carregar_dados(args.dados, idioma=args.idioma)
    exibir_resumo_dados(textos)

    # -------------------------------------------------------------------------
    # 4. Carrega tokenizador e modelo, aplica LoRA
    # -------------------------------------------------------------------------
    tokenizador = carregar_tokenizador(nome_modelo_base)
    modelo = carregar_modelo_base(nome_modelo_base, dispositivo, dtype)
    modelo = aplicar_lora(modelo, obter_valor(config, "lora", padrao={}))

    # Habilita checkpointing de gradiente para economizar memória (incompatível com use_cache)
    modelo.config.use_cache = False
    modelo.enable_input_require_grads()

    # -------------------------------------------------------------------------
    # 5. Prepara o dataset
    # -------------------------------------------------------------------------
    dataset = preparar_dataset(textos, tokenizador, block_size)

    # DataCollator para language modeling causal (sem masked language modeling)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizador,
        mlm=False,  # GPT-2 é causal (não usa mascaramento como BERT)
    )

    # -------------------------------------------------------------------------
    # 6. Define os argumentos de treinamento
    # -------------------------------------------------------------------------
    args_treino = TrainingArguments(
        output_dir=diretorio_saida,
        num_train_epochs=num_epocas,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=obter_valor(config, "treinamento", "gradient_accumulation_steps", padrao=4),
        learning_rate=obter_valor(config, "treinamento", "learning_rate", padrao=2e-4),
        warmup_steps=obter_valor(config, "treinamento", "warmup_steps", padrao=50),
        logging_steps=obter_valor(config, "treinamento", "logging_steps", padrao=10),
        save_steps=obter_valor(config, "treinamento", "save_steps", padrao=100),
        save_total_limit=obter_valor(config, "treinamento", "save_total_limit", padrao=2),
        fp16=usar_fp16,        # float16 na GPU, float32 na CPU
        report_to="none",      # Desabilita integrações externas (wandb, tensorboard)
        logging_dir=None,      # Sem logs separados
        dataloader_num_workers=0,  # Evita problemas de multiprocessamento no Windows/Docker
    )

    # -------------------------------------------------------------------------
    # 7. Executa o treinamento
    # -------------------------------------------------------------------------
    logger.info("Iniciando treinamento...")

    trainer = Trainer(
        model=modelo,
        args=args_treino,
        train_dataset=dataset,
        data_collator=collator,
        tokenizer=tokenizador,
    )

    resultado = trainer.train()

    tempo_total = time.time() - inicio

    print("\n" + "=" * 60)
    print("  TREINAMENTO CONCLUÍDO")
    print("=" * 60)
    print(f"  Loss final     : {resultado.training_loss:.4f}")
    print(f"  Tempo total    : {tempo_total / 60:.1f} minutos")
    print(f"  Passos totais  : {resultado.global_step}")
    print("=" * 60 + "\n")

    # -------------------------------------------------------------------------
    # 8. Funde os pesos LoRA e salva o modelo final
    # -------------------------------------------------------------------------
    fundir_e_salvar(modelo, tokenizador, diretorio_saida)

    print(f"\nModelo salvo em: {diretorio_saida}")
    print(f"Para servir o modelo, execute: NOME_MODELO={nome_modelo} docker compose up servidor\n")


if __name__ == "__main__":
    args = analisar_argumentos()
    executar_treinamento(args)
