"""Boot-time health checks for the external services the robot depends on."""

import logging
import time

from src.clients import MudraClient, SLMClient

logger = logging.getLogger(__name__)


def wait_for_services(
    mudra: MudraClient,
    slm: SLMClient,
    retries: int = 30,
    interval: float = 2.0,
) -> bool:
    """
    Polls the mudra API and SLM gateway until both are healthy (or retries run
    out). Returns True when both are up; logs which service is missing.
    """
    for attempt in range(1, retries + 1):
        mudra_ok = mudra.health()
        slm_ok = slm.health()
        if mudra_ok and slm_ok:
            print(f"Serviços prontos (mudra={mudra.base_url}, slm={slm.base_url}).")
            return True
        pendentes = [
            nome
            for nome, ok in (("mudra-api", mudra_ok), ("slm-gateway", slm_ok))
            if not ok
        ]
        print(
            f"Aguardando serviços ({attempt}/{retries}): {', '.join(pendentes)} "
            "indisponível(is)..."
        )
        time.sleep(interval)

    print(
        "ERRO: serviços não subiram a tempo. Confira:\n"
        f"  - mudra-api: docker compose up -d (Detector_Visual_de_mudras) -> {mudra.base_url}/health\n"
        f"  - slm-gateway: docker compose up -d gateway (SLM) -> {slm.base_url}/saude"
    )
    return False
