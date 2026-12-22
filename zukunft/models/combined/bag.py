"""Refit a stochastic model with several independent seeds."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from attrs import field, frozen

from zukunft.models.capabilities import inputs
from zukunft.panel import Panel

from .base import BaseNestedModel

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted
    from zukunft.models.neural import Neural
    from zukunft.models.pretrained import Pretrained
    from zukunft.models.tabular import Tabular
    from zukunft.transforms import TransformStage


@frozen
class Bag(BaseNestedModel):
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

    model: Neural | Pretrained | Tabular
    seeds: int | tuple[int, ...] = 5
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the columns used by each replica."""
        return inputs(self.model, panel)

    def fit_members(self, panel: Panel, h: int, q: tuple[float, ...]) -> tuple[Fitted, ...]:
        """Train independently seeded replicas on the same panel."""
        from zukunft.forecaster import Forecaster

        seeds = range(self.seeds) if isinstance(self.seeds, int) else self.seeds
        if not seeds:
            raise ValueError("Bag requires at least one seed")
        fits = []
        for seed in seeds:
            if hasattr(self.model, "seed"):
                replica = self.model.replace(seed=seed)
            elif hasattr(self.model, "with_seed"):
                replica = self.model.with_seed(seed)
            else:
                raise ValueError("Bag needs a model with seed or random_state")
            fits.append(Forecaster({"inner": replica}).fit(panel, h, q))
        return tuple(fits)

    def reduce_values(self, values: pl.Expr) -> pl.Expr:
        """Average the replica predictions."""
        return values.mean()
