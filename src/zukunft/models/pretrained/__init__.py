"""Optional zero-shot model adapters.

Only the hosted TimeGPT adapter transmits a panel to a remote service. All
other adapters resolve checkpoint files and run inference on the local host.
"""

from .base import Pretrained as Pretrained
from .chronos import Chronos
from .time_gpt import TimeGPT
from .times_fm import TimesFM

__all__ = ["Chronos", "TimesFM", "TimeGPT"]
