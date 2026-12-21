"""Standard benchmark panels, complete with holdouts and scoring rules."""

from .builtin import air_passengers, synthetic
from .bundle import Dataset
from .competitions import m1, m3, m4, monash, tourism
from .hierarchy import hierarchical
from .long_term import long_horizon
from .retail import m5, vn1, vn2
from .sources import catalog

__all__ = [
    "Dataset",
    "catalog",
    "synthetic",
    "air_passengers",
    "m1",
    "m3",
    "m4",
    "m5",
    "vn1",
    "vn2",
    "hierarchical",
    "long_horizon",
    "monash",
    "tourism",
]
