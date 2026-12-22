"""Compatibility exports for the original model extension API."""

from .batches import Batch
from .contracts import Capabilities, GlobalModel, LocalModel
from .expressions import Kernel as Kernel
from .expressions import kernel
from .expressions import recency as recency

__all__ = ["Batch", "Capabilities", "LocalModel", "GlobalModel", "kernel"]
