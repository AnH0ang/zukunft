"""Convert backend predictions to point and interpolated quantile columns."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from ...base.frames import qname

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from torch import Tensor

type ForecastArray = ArrayLike | Tensor | list[Tensor]


def as_array(x: ForecastArray) -> np.ndarray:
    """Move prediction tensors to the CPU and convert them to NumPy arrays."""
    if isinstance(x, list):
        return np.stack([as_array(i) for i in x])
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=float)


def prediction_frame(
    point: ForecastArray,
    predictions: ForecastArray,
    levels: Sequence[float],
    requested: Sequence[float],
) -> pl.DataFrame:
    """Combine point forecasts and interpolated quantiles in a Polars frame."""
    mean = as_array(point).reshape(-1)
    result = {"pred": mean}
    if requested:
        data = as_array(predictions).reshape(len(mean), len(levels))
        order = np.argsort(levels)
        axis = np.asarray(levels)[order]
        data = data[:, order]
        for q in requested:
            if q < axis[0] - 1e-7 or q > axis[-1] + 1e-7:
                raise ValueError(
                    f"Requested quantile {q} outside checkpoint range [{axis[0]}, {axis[-1]}]"
                )
            right = min(int(axis.searchsorted(q)), len(axis) - 1)
            if right == 0 or abs(axis[right] - q) < 1e-7:
                v = data[:, right]
            else:
                r = (q - axis[right - 1]) / (axis[right] - axis[right - 1])
                v = (1 - r) * data[:, right - 1] + r * data[:, right]
            result[qname(q)] = v
    return pl.DataFrame(result)
