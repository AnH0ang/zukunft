"""Model the one-step errors left by the base model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from attrs import field, frozen

from zukunft.models.capabilities import inputs
from zukunft.panel import Panel

from .base import BaseNestedModel

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted
    from zukunft.models.dispatch import Trainable
    from zukunft.transforms import TransformStage


@frozen
class Residual(BaseNestedModel):
    """Model the one-step errors left by the base model.

    A second model learns to predict the difference between each observation
    and the base model's one-step prediction. Its forecast is added to the
    base forecast at each horizon step. This generalizes Zhang's hybrid
    approach by letting you choose both models.

    Parameters
    ----------
    base
        Model that supplies the initial forecast.
    model
        Correction model fitted to the base model's residuals.
    transforms
        Shared outer transformations.

    Returns
    -------
    Residual
        Additive forecast of level and corrections.

    References
    ----------
    [G. Peter Zhang (2003). "Time series forecasting using a hybrid ARIMA
    and neural network model"](https://doi.org/10.1016/S0925-2312(01)00702-0).
    """

    base: Trainable
    model: Trainable
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)

    @staticmethod
    def residual_panel(p: Panel, base: Fitted) -> Panel:
        """Replace the target with the base model’s one-step residuals."""
        residuals = base.residuals().select(*p.keys, p.time, "residual")
        return p.replace(
            frame=p.frame.drop(p.target)
            .join(residuals.lazy(), on=[*p.keys, p.time], how="left", nulls_equal=True)
            .rename({"residual": p.target})
            # The base method has no one-step prediction during its warmup.
            .filter(
                pl.col(p.time)
                >= pl.col(p.time).filter(pl.col(p.target).is_not_null()).min().over(p.keys)
            )
        )

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve inputs of both the base model and its correction."""
        return tuple(dict.fromkeys((*inputs(self.base, panel), *inputs(self.model, panel))))

    def fit_members(self, panel: Panel, h: int, q: tuple[float, ...]) -> tuple[Fitted, ...]:
        """Fit the base model and then train the correction on its residuals."""
        from zukunft.forecaster import Forecaster

        base = Forecaster({"inner": self.base}).fit(panel, h, q)
        residuals = self.residual_panel(panel, base)
        return base, Forecaster({"inner": self.model}).fit(residuals, h, q)

    def panels(self, panel: Panel, fits: tuple[Fitted, ...]) -> tuple[Panel, Panel]:
        """Supply the original panel and its residuals to the respective models."""
        return panel, self.residual_panel(panel, fits[0])

    def reduce_values(self, values: pl.Expr) -> pl.Expr:
        """Add the predicted correction to the base forecast."""
        return values.sum()
