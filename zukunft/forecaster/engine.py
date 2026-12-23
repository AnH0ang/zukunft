"""Train and reuse a model together with its fitted transformations."""

from __future__ import annotations

from typing import Any

import polars as pl
from attrs import define

from zukunft.frames.batches import history, partitions, restrict, subset
from zukunft.models.capabilities import inputs
from zukunft.models.combined import BaseNestedModel
from zukunft.models.contracts import Batch
from zukunft.models.dispatch import Trainable, is_frame_model, is_local, is_panel_model, transforms
from zukunft.models.tabular.fitted import FittedTabular
from zukunft.panel import Panel
from zukunft.transforms import apply_transforms, fit_transforms, invert_transforms, smearing

from .local import fit_local, predict_local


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
        cls,
        model: Trainable,
        panel: Panel,
        h: int,
        quantiles: tuple[float, ...],
        keys: pl.DataFrame | None = None,
    ) -> FittedModel:
        """Fit the transforms and model for a subset of series."""
        if hasattr(model, "bind"):
            model = model.bind(panel.freq)
        raw = restrict(panel, keys)
        stages = transforms(model)
        scaled, state = fit_transforms(stages, raw)
        data: object
        if is_local(model):
            data = fit_local(model, scaled, h, quantiles)
        elif isinstance(model, BaseNestedModel):
            data = model.fit_members(scaled, h, quantiles)
        elif is_panel_model(model):
            data = model.fit(scaled, h, quantiles or None)
        else:
            batches = (
                Batch(history(batch, inputs(model, batch)), panel.roles)
                for batch in partitions(scaled)
            )
            data = model.fit(batches, h=h, quantiles=quantiles or None)
        fit = cls(model, data, scaled, state, keys)
        if stages:
            smearing(state, stages, raw, fit.insample)
        return fit

    def applies_to(self, future: pl.DataFrame) -> bool:
        """Skip a restricted fit when none of its series were requested."""
        if self.keys is None:
            return True
        keys = self.panel.keys
        return not self.keys.join(
            future.select(keys), on=keys, how="semi", nulls_equal=True
        ).is_empty()

    def predict(
        self,
        panel: Panel,
        h: int,
        quantiles: tuple[float, ...],
        update: bool = False,
        components: bool = False,
        errors: pl.DataFrame | None = None,
        seed: int | None = None,
        where: pl.Expr | None = None,
        future: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """Forecast the selected series and restore the original target scale."""
        model = self.model
        stages = transforms(model)
        raw = restrict(panel, self.keys)
        scaled = apply_transforms(stages, raw, self.states) if update else subset(self.panel, where)
        if components and not is_frame_model(model):
            raise ValueError(f"{type(model).__name__} does not expose components")

        # A validated known column spanning the horizon proves all future
        # rows exist. Nested models construct their own forecast grids.
        complete = (
            future is not None
            and scaled is panel
            and any(c not in panel._omitted and panel.lead.get(c, h) >= h for c in panel.known)
        )
        if isinstance(model, BaseNestedModel):
            pred = model.predict_members(self.data, scaled, h, quantiles, update)
        elif is_local(model):
            grid = None
            if future is not None and is_frame_model(model) and not model.known:
                grid = future.select(*panel.keys, panel.time)
                if self.keys is not None:
                    grid = grid.join(
                        self.keys,
                        on=panel.keys,
                        how="semi",
                        nulls_equal=True,
                        maintain_order="left",
                    )
            extended = scaled if grid is not None or complete else scaled.extend(h)
            pred = predict_local(model, extended, self.data, h, quantiles, update, components, grid)
        else:
            if not complete and future is not None and isinstance(self.data, FittedTabular):
                complete = self.data.covers_future(scaled, h, future)
            extended = scaled if complete else scaled.extend(h)
            if seed is not None and hasattr(self.data, "draw"):
                pred = self.data.draw(extended, h, seed)
            elif is_panel_model(model):
                kwargs = {} if errors is None else {"errors": errors}
                pred = self.data.predict(extended, h, quantiles or None, **kwargs)
            else:
                ids = [*panel.keys, panel.time]
                batch = Batch(
                    extended.frame.select(*ids, *inputs(model, panel)).sort(ids).collect(),
                    panel.roles,
                )
                pred = model.predict(self.data, batch, h=h, quantiles=quantiles or None)
        if components or not stages:
            return pred
        return invert_transforms(stages, pred.sort(*panel.keys, panel.time), self.states, raw)

    def raw_insample(self) -> pl.DataFrame:
        """Return fitted values on the scale used to train the model."""
        model, panel = self.model, self.panel
        if hasattr(model, "insample_frame"):
            data = history(panel, inputs(model, panel))
            return model.insample_frame(self.data, data, list(panel.keys), panel.time)
        if hasattr(self.data, "insample"):
            return self.data.insample()
        raise ValueError(f"{type(model).__name__} does not expose one-step in-sample predictions")

    def insample(self, panel: Panel) -> pl.DataFrame:
        """Return one-step predictions on the original scale."""
        raw = self.raw_insample()
        stages = transforms(self.model)
        if not stages:
            return raw
        return invert_transforms(stages, raw, self.states, restrict(panel, self.keys))
