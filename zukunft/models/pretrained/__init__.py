"""Optional zero-shot model adapters for local inference."""

from .base import Pretrained as Pretrained
from .chronos import Chronos
from .times_fm import TimesFM

__all__ = ["Chronos", "TimesFM"]
