"""Training and inference for combinations of named and nested forecasters."""

from ._base import _Named as _Named
from ._base import _Nested as _Nested
from .bag import Bag
from .ensemble import Ensemble
from .hurdle import Hurdle

# Older saved forecasts refer to these classes by the family module.
from .hurdle import _Positive as _Positive
from .hurdle import _Probability as _Probability
from .residual import Residual
from .stack import Stack

__all__ = ["Ensemble", "Stack", "Bag", "Residual", "Hurdle"]
