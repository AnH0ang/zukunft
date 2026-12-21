"""Optional zero-shot model adapters.

Only the hosted TimeGPT adapter transmits a panel to a remote service. All
other adapters resolve checkpoint files and run inference on the local host.
"""

from ._base import Pretrained as Pretrained

# Older saved forecasts refer to the fitted class by the family module.
from ._base import _Fitted as _Fitted
from .chronos import Chronos
from .time_gpt import TimeGPT
from .times_fm import TimesFM

__all__ = ["Chronos", "TimesFM", "TimeGPT"]
