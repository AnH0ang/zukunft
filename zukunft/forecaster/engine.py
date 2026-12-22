"""Train and reuse a model together with its fitted transformations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeIs

import polars as pl
from attrs import define

from ..base import Batch
from ..base.batches import history, inputs, partitions, restrict
from ..base.frames import subset
from ..models.combined import BaseNestedModel
from ..panel import Panel
from ..transforms import apply_transforms, fit_transforms, invert_transforms, smearing
from .local import fit_local, frame_model, local, predict_local

if TYPE_CHECKING:
    from ..base import GlobalModel, Kernel, LocalModel
    from ..models.combined import BaseNamedModel
    from ..models.neural import Neural
    from ..models.pretrained import Pretrained
    from ..models.statistical import Statistical
    from ..models.tabular import Tabular
    from ..transforms import TransformStage

# Each extension chooses its own state type. A forecaster can hold several at once.
type LocalSpec = Statistical | Kernel | LocalModel[Any]
type PanelModel = Tabular | Neural | Pretrained
type Trainable = LocalSpec | GlobalModel[Any] | BaseNestedModel | PanelModel
type Model = Trainable | BaseNamedModel


def _panel_model(model: PanelModel | GlobalModel[Any]) -> TypeIs[PanelModel]:
    """Panel models declare inputs and fit a whole panel instead of batches."""
    return hasattr(model, "inputs")


def transforms(model: Model) -> tuple[TransformStage, ...]:
    """List the transformations requested by a model."""
    return tuple(getattr(model, "transforms", ()))


@define(eq=False)
class FittedModel:
    """One fitted model and its transform states for a set of series."""

    model: Trainable
    data: Any
    panel: Panel
    states: dict[str, pl.DataFrame]
    keys: pl.DataFrame | None = None

    @classmethod
    def train(
        cls, m: Trainable, p: Panel, h: int, q: tuple[float, ...], keys: pl.DataFrame | None = None
    ) -> FittedModel:
        """Fit the transforms and model for a subset of series."""
        if hasattr(m, "bind"):
            m = m.bind(p.freq)
        raw = restrict(p, keys)
        stages = transforms(m)
        scaled, state = fit_transforms(stages, raw)
        if local(m):
            data = fit_local(m, scaled, h, q)
        elif isinstance(m, BaseNestedModel):
            data = m.fit_members(scaled, h, q)
        elif _panel_model(m):
            data = m.fit(scaled, h, q or None)
        else:
            batches = (Batch(history(b, inputs(m, b)), p.roles) for b in partitions(scaled))
            data = m.fit(batches, h=h, quantiles=q or None)
        fit = cls(m, data, scaled, state, keys)
        if stages:
            smearing(state, stages, raw, fit.insample)
        return fit

    def predict(
        self,
        p: Panel,
        h: int,
        q: tuple[float, ...],
        update: bool = False,
        components: bool = False,
        errors: pl.DataFrame | None = None,
        seed: int | None = None,
        where: pl.Expr | None = None,
        future: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """Forecast the selected series and restore the original target scale."""
        m = self.model
        stages = transforms(m)
        panel = restrict(p, self.keys)
        scaled = (
            apply_transforms(stages, panel, self.states) if update else subset(self.panel, where)
        )
        if components and not frame_model(m):
            raise ValueError(f"{type(m).__name__} does not expose components")

        # A validated known column spanning the horizon proves all future
        # rows exist. Nested models construct their own forecast grids.
        complete = (
            future is not None
            and scaled is p
            and any(c not in p._omitted and p.lead.get(c, h) >= h for c in p.known)
        )
        if isinstance(m, BaseNestedModel):
            pred = m.predict_members(self.data, scaled, h, q, update)
        elif local(m):
            grid = None
            if future is not None and frame_model(m) and not m.known:
                grid = future.select(*p.keys, p.time)
                if self.keys is not None:
                    grid = grid.join(
                        self.keys, on=p.keys, how="semi", nulls_equal=True, maintain_order="left"
                    )
            ext = scaled if grid is not None or complete else scaled.extend(h)
            pred = predict_local(m, ext, self.data, h, q, update, components, grid)
        else:
            ext = scaled if complete else scaled.extend(h)
            if seed is not None and hasattr(self.data, "draw"):
                pred = self.data.draw(ext, h, seed)
            elif _panel_model(m):
                kwargs = {} if errors is None else {"errors": errors}
                pred = self.data.predict(ext, h, q or None, **kwargs)
            else:
                ids = [*p.keys, p.time]
                batch = Batch(ext.frame.select(*ids, *inputs(m, p)).sort(ids).collect(), p.roles)
                pred = m.predict(self.data, batch, h=h, quantiles=q or None)
        if components or not stages:
            return pred
        return invert_transforms(stages, pred.sort(*p.keys, p.time), self.states, panel)

    def raw_insample(self) -> pl.DataFrame:
        """Return fitted values on the scale used to train the model."""
        m, p = self.model, self.panel
        if hasattr(m, "insample_frame"):
            data = history(p, inputs(m, p))
            return m.insample_frame(self.data, data, list(p.keys), p.time)
        if hasattr(self.data, "insample"):
            return self.data.insample()
        raise ValueError(f"{type(m).__name__} does not expose one-step in-sample predictions")

    def insample(self, p: Panel) -> pl.DataFrame:
        """Return one-step predictions on the original scale."""
        raw = self.raw_insample()
        stages = transforms(self.model)
        if not stages:
            return raw
        return invert_transforms(stages, raw, self.states, restrict(p, self.keys))
