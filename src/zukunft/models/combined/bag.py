"""Refit a stochastic model with several independent seeds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from ...panel import Panel
from ._base import _Nested


@dataclass(frozen=True)
class Bag(_Nested):
    """Refit a stochastic model with several independent seeds.

    Parameters
    ----------
    model
        Model with a configurable random seed.
    seeds
        Number of replicas or explicit seeds.
    transforms
        Target transformations before fitting the replicas.

    Returns
    -------
    Bag
        Average over independent fits.

    Examples
    --------
    >>> import zukunft as zk
    >>> zk.models.Bag(zk.models.MLP(context=12), seeds=4).seeds
    4
    """

    model: Any
    seeds: int | tuple[int, ...] = 5
    transforms: tuple = ()

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the columns used by each replica."""
        from ..._engine import inputs

        return inputs(self.model, panel)

    def _fit(self, panel: Panel, h: int, q: tuple) -> tuple:
        from ...forecaster import Forecaster

        seeds = range(self.seeds) if isinstance(self.seeds, int) else self.seeds
        if not seeds:
            raise ValueError("Bag requires at least one seed")
        fits = []
        for seed in seeds:
            if hasattr(self.model, "seed"):
                replica = self.model.replace(seed=seed)
            elif hasattr(self.model, "_seeded"):
                replica = self.model._seeded(seed)
            else:
                raise ValueError("Bag needs a model with seed or random_state")
            fits.append(Forecaster({"inner": replica}).fit(panel, h, q))
        return tuple(fits)

    def _reduce(self, values: pl.Expr) -> pl.Expr:
        return values.mean()
