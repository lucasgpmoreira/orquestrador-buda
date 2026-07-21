"""Apparent facial-expression detection."""

from .detector import EmotionDetector, classify_expression
from .smoothing import EmotionSmoother
from .types import EmotionState

__all__ = ["EmotionDetector", "EmotionState", "EmotionSmoother", "classify_expression"]
