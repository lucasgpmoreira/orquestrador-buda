"""Client for the mudra detection API (Detector_Visual_de_mudras)."""

import base64
import logging
from dataclasses import dataclass, field

import cv2
import numpy as np
import requests
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MudraDetection:
    label: str
    probability: float
    topk: list[dict] = field(default_factory=list)
    hands: list[list[list[float]]] = field(default_factory=list)  # 21 [x,y] 0-1 por mão
    n_hands: int = 0


class MudraClient:
    """Sends BGR frames to POST /predict/base64 and parses the result."""

    def __init__(self, base_url: str, timeout: float = 3.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def detect(self, frame_bgr: NDArray[np.uint8]) -> MudraDetection | None:
        """Returns the detected mudra, or None if no hands / low signal / network error."""
        ok, jpeg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            logger.warning("Falha ao codificar frame para JPEG.")
            return None

        payload = {"image": base64.b64encode(jpeg.tobytes()).decode("ascii")}
        try:
            r = self.session.post(
                f"{self.base_url}/predict/base64", json=payload, timeout=self.timeout
            )
            r.raise_for_status()
            data = r.json()
        except requests.RequestException as error:
            logger.warning(f"API de mudras indisponível: {error}")
            return None

        if not data.get("detected") or not data.get("label"):
            return None
        return MudraDetection(
            label=data["label"],
            probability=float(data.get("probability") or 0.0),
            topk=data.get("topk", []),
            hands=data.get("hands", []),
            n_hands=int(data.get("n_hands") or 0),
        )

    def health(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=3.0)
            return r.status_code == 200
        except requests.RequestException:
            return False
