"""LLM-FK. Importing this package performs no I/O or model requests."""

from .types import PreparedDataset, DetectionResult
from .preprocess import preprocess
from .pipeline import detect

__version__ = "0.3.0"


__all__ = ["PreparedDataset", "DetectionResult", "preprocess", "detect"]
