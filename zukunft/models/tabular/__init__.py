"""Global tabular forecasting strategies."""

from .base import Tabular as Tabular
from .direct import Direct
from .dirrec import DirRec
from .multi_output import MultiOutput
from .recursive import Recursive

__all__ = ["Direct", "DirRec", "MultiOutput", "Recursive"]
