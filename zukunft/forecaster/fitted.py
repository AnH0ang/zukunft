"""Predictions, diagnostics and snapshots of a trained forecast procedure."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, overload

import polars as pl
from attrs import define, evolve, field

from zukunft.evaluation import with_static
from zukunft.frames import Frame, qname
from zukunft.frames import quantiles as levels
from zukunft.frames.batches import batch_size, subset
from zukunft.frames.output import finish, sink_batches
from zukunft.models.combined import BaseNamedModel
from zukunft.panel import Length, Panel

from . import persistence, prediction, reports
from .engine import FittedModel
from .origin import future_grid, horizon, missing, prepare

if TYPE_CHECKING:
    from zukunft.models.dispatch import NamedModel
    from zukunft.models.tabular.adapter import Predictor
    from zukunft.uncertainty.sampling import Dependence, ErrorDistribution

    from .procedure import Forecaster


@define
class Fitted:
    """Trained models, parameter frames, and the original forecast specification.

    Parameters
    ----------
    spec
        Forecasting procedure that produced the fit.
    panel
        Panel used for fitting.
    h
        Horizon in steps resolved during fitting.
    quantiles
        Probability levels requested at fit time.
    state
        Frames of fitted parameters, calibration scores and model weights by name.

    Returns
    -------
    Fitted
        Use Forecaster.fit to construct a fitted object.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> f.predict().height
    2
    """

    spec: Forecaster
    panel: Panel
    _history: Panel = field(alias="_history")
    h: int
    quantiles: tuple[float, ...]
    state: dict[str, pl.DataFrame] = field(factory=dict)
    _fits: dict[str, list[FittedModel]] = field(factory=dict, alias="_fits")
    _reports: list[pl.DataFrame] = field(factory=list, alias="_reports")
    _meta: dict[str, Predictor] = field(factory=dict, alias="_meta")

    def _select_models(self, names: Sequence[str]) -> Fitted:
        """Reuse only the requested fits and their ensemble dependencies."""
        if not names or set(names) - self.spec.models.keys():
            raise ValueError("models must name fitted models")
        spec = self.spec.replace(models=self.spec.dependencies(names))
        fits = {name: group for name, group in self._fits.items() if name in spec.models}
        return evolve(self, spec=spec, _fits=fits)

    def report(self) -> pl.DataFrame:
        """Return one status and any substitution reason per series and model."""
        return reports.training_report(self)

    def missing(self, h: Length | None = None) -> pl.DataFrame:
        """List missing future covariates within their declared lead times."""
        return missing(self._history, self.h if h is None else horizon(h, self.panel))

    def predict_raw(
        self,
        p: Panel,
        n: int,
        q: tuple[float, ...],
        update: bool = False,
        components: bool = False,
        where: pl.Expr | None = None,
    ) -> pl.DataFrame:
        """Predict each fitted model before applying adjustments and calibration."""
        if n > self.h:
            for name, model in self.spec.models.items():
                capabilities = getattr(model, "capabilities", None)
                if getattr(capabilities, "requires_h", False):
                    raise ValueError(
                        f"{name} requested horizon exceeds fitted horizon, increase h during fit"
                    )
        ids = [*p.keys, p.time]
        future = future_grid(p, n, self._reports if p is self._history else ())
        if p.known and len(bad := missing(p, n, future)):
            raise ValueError(
                "predict needs future known values. "
                f"Fill the rows in fitted.missing().\n{bad.head()}"
            )
        values = ["trend", "seasonal", "covariates"] if components else ["pred", *map(qname, q)]
        if future.is_empty():
            return prediction.empty(future, ids, values)

        predictions: dict[str, pl.DataFrame] = {}
        for name, model in self.spec.models.items():
            if isinstance(model, BaseNamedModel):
                if not components and all(key in predictions for key in model.members):
                    members = pl.concat([predictions[key] for key in model.members])
                    predictions[name] = self.combine_members(name, model, members, p)
                continue

            frames = [
                fit.predict(p, n, q, update, components, where=where, future=future)
                for fit in self._fits[name]
                if where is None or fit.applies_to(future)
            ]
            if frames:
                predictions[name] = prediction.align(name, frames, future, ids, values)
        if not predictions:
            return prediction.empty(future, ids, values)
        return pl.concat(list(predictions.values()))

    def combine_members(
        self, name: str, model: NamedModel, frame: pl.DataFrame, panel: Panel
    ) -> pl.DataFrame:
        """Apply the fitted combination rule to the aligned member forecasts."""
        grouped = with_static(frame, panel, getattr(model, "by", ()))
        state = self._meta.get(name, self.state.get(name))
        return model.aggregate(grouped, state, name).select(frame.columns)

    def adjust(
        self, frame: pl.DataFrame, panel: Panel, *, constraints_only: bool = False
    ) -> pl.DataFrame:
        """Apply the fitted adjustments or just the output constraints."""
        for stage in self.spec.adjustments:
            if not constraints_only or stage._constraint:
                frame = stage.adjust(frame, panel, self)
        return frame

    @overload
    def predict(
        self,
        h: Length | None = None,
        quantiles: Sequence[float] | None = None,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: None = None,
    ) -> pl.DataFrame: ...
    @overload
    def predict(
        self,
        h: Length | None = None,
        quantiles: Sequence[float] | None = None,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
    ) -> Frame: ...
    def predict(
        self,
        h: Length | None = None,
        quantiles: Sequence[float] | None = None,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
    ) -> Frame:
        """Forecast from the trained parameters, optionally updating the history."""
        n = self.h if h is None else horizon(h, self.panel)
        q = self.quantiles if quantiles is None else levels(quantiles)
        method = self.spec.uncertainty
        p = self._history if data is None else prepare(data, self.spec.preprocessing)[0]
        if p.roles != self.panel.roles or p.freq != self.panel.freq:
            raise ValueError("predict data must have the fitted panel roles and frequency")
        method.check_request(self, n, q)
        reconcile = self.spec.reconciles
        model_q = () if reconcile else method.model_quantiles(q)
        self.spec._bind(p, model_q)
        independent = not self.spec.uses_multiple_series and not any(
            getattr(m, "multivariate", False) for m in self.spec.models.values()
        )
        model_filter = where if independent else None
        p = subset(p, model_filter)
        if sink is not None and independent and not (q and method._path_intervals):
            size = batch_size()
            keys = p.frame.select(p.keys).unique().sort(p.keys).collect()
            if keys.height > size:
                batches = (
                    self.predict(
                        n, q, data, where=pl.struct(*p.keys).is_in(batch.to_struct().implode())
                    )
                    for batch in keys.iter_slices(size)
                )
                return sink_batches(batches, p, sink)

        pred = self.predict_raw(p, n, model_q, data is not None, where=model_filter)
        pred = self.adjust(pred, p)
        if q and (method._path_intervals or reconcile):
            from zukunft.uncertainty.paths import path_quantiles

            paths = self.sample(method.n, h=n, data=data)
            pred = path_quantiles(pred, paths, q)
        elif q:
            pred = method.intervals(self, p, pred, q)
        pred = prediction.order_quantiles(pred)
        return finish(prediction.select_series(pred, p, where), p, sink)

    @overload
    def sample(
        self,
        n: int,
        h: Length | None = None,
        seed: int | None = None,
        dependence: Dependence = "joint",
        errors: ErrorDistribution = "bootstrap",
        where: pl.Expr | None = None,
        sink: None = None,
        *,
        data: Panel | None = None,
    ) -> pl.DataFrame: ...
    @overload
    def sample(
        self,
        n: int,
        h: Length | None = None,
        seed: int | None = None,
        dependence: Dependence = "joint",
        errors: ErrorDistribution = "bootstrap",
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
        *,
        data: Panel | None = None,
    ) -> Frame: ...
    def sample(
        self,
        n: int,
        h: Length | None = None,
        seed: int | None = None,
        dependence: Dependence = "joint",
        errors: ErrorDistribution = "bootstrap",
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
        *,
        data: Panel | None = None,
    ) -> Frame:
        """Simulate reproducible joint or independent forecast paths."""
        from zukunft.uncertainty.paths import sample

        panel = self._history if data is None else prepare(data, self.spec.preprocessing)[0]
        batches = sample(
            self,
            panel,
            n,
            self.h if h is None else horizon(h, panel),
            seed,
            dependence,
            errors,
            data is not None,
        )
        if sink is not None:
            return sink_batches(
                (finish(prediction.select_series(batch, panel, where), panel) for batch in batches),
                panel,
                sink,
            )
        return finish(prediction.select_series(pl.concat(list(batches)), panel, where), panel)

    def insample(self) -> pl.DataFrame:
        """Collect one-step predictions with raw observations."""
        return reports.insample(self)

    def residuals(self) -> pl.DataFrame:
        """Subtract fitted values from observations."""
        return self.insample().with_columns((pl.col("actual") - pl.col("pred")).alias("residual"))

    def importance(self) -> pl.DataFrame:
        """Collect available estimator importances by step."""
        return reports.importance(self)

    def components(self) -> pl.DataFrame:
        """Decompose predictions into trend, seasonality and regressor contributions."""
        return finish(self.predict_raw(self._history, self.h, (), components=True), self.panel)

    def save(self, path: str | Path) -> None:
        """Write a version-stamped spec, Parquet states and model payloads."""
        persistence.save(self, Path(path))


def load(path: str | Path) -> Fitted:
    """Load a trusted fitted directory after checking package versions.

    Parameters
    ----------
    path
        Directory written by Fitted.save. Only load trusted files.

    Returns
    -------
    Fitted
        Restored models with their trained state.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as path:
    ...     f.save(path)
    ...     assert zk.load(path).predict().equals(f.predict())
    """
    return persistence.restore(Path(path))
