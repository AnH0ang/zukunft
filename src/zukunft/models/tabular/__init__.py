"""Global tabular forecasting strategies."""

from ._base import Tabular as Tabular

# Older saved forecasts refer to these classes by the family module.
from ._fitted import _EstimatorSet as _EstimatorSet
from ._fitted import _Fitted as _Fitted
from .direct import Direct
from .multi_output import MultiOutput
from .recursive import Recursive

__all__ = ["Direct", "MultiOutput", "Recursive"]
