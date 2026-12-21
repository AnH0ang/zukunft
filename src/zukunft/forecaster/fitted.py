"""Predictions, diagnostics and snapshots of a trained forecast procedure."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, overload

import polars as pl
from attrs import define, field

from ..base.batches import batch_size
from ..base.frames import Frame, finish, qcols, qname, sink_batches, subset
from ..base.frames import quantiles as levels
from ..evaluation import with_actual, with_static
from ..models.combined import BaseNamedModel
from ..panel import Length, Panel, offset
from . import engine
from .origin import future_grid, horizon, missing, prepare
from .reports import fit_report

if TYPE_CHECKING:
    from ..models.tabular.adapter import Predictor
    from .paths import Dependence, ErrorDistribution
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
    _fits: dict[str, list[engine.FittedModel]] = field(factory=dict, alias="_fits")
    _reports: list[pl.DataFrame] = field(factory=list, alias="_reports")
    _meta: dict[str, Predictor] = field(factory=dict, alias="_meta")

    def _record(self, name: str, fit: engine.FittedModel, keys: pl.DataFrame) -> None:
        self._fits[name].append(fit)
        self._reports.append(fit_report(keys, name, fit.model, states=fit.states))
        frames = {f"{name}.{k}": v for k, v in fit.states.items()}
        if isinstance(fit.data, pl.DataFrame):
            frames[name] = fit.data
        for key, val in frames.items():
            self.state[key] = (
                pl.concat([self.state[key], val], how="diagonal_relaxed")
                if key in self.state
                else val
            )

    def _substitute(self, name: str, keys: pl.DataFrame, reason: str) -> None:
        m = self.spec.fallback
        if m is None:
            self._reports.append(fit_report(keys, name, self.spec.models[name], "skipped", reason))
            return
        self._fits[name].append(
            engine.FittedModel.train(
                m,
                self._history,
                self.h,
                self.spec.uncertainty.model_quantiles(self.quantiles),
                keys,
            )
        )
        self._reports.append(fit_report(keys, name, m, "fallback", reason))

    def report(self) -> pl.DataFrame:
        """Return one status and any substitution reason per series and model."""
        report = pl.concat(self._reports)
        extras = []
        for name, fits in self._fits.items():
            for fit in fits:
                unseen = getattr(fit.data, "unseen", None)
                if isinstance(unseen, pl.DataFrame):
                    extras.append(unseen.with_columns(model=pl.lit(name, dtype=pl.Categorical)))
        if extras:
            report = report.join(
                pl.concat(extras), on=[*self.panel.keys, "model"], how="left", nulls_equal=True
            )
        return report.sort(*self.panel.keys, "model")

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
                if getattr(getattr(model, "capabilities", None), "requires_h", False):
                    raise ValueError(
                        f"{name} requested horizon exceeds fitted horizon, increase h during fit"
                    )
        ids = [*p.keys, p.time]
        future = future_grid(p, n, self._reports if p is self._history else ())
        if p.known and len(bad := missing(p, n, future)):
            raise ValueError(
                f"predict needs future known values. Fill the rows in fitted.missing().\n{bad.head()}"
            )
        predictions = {}
        values = (
            ["trend", "seasonal", "covariates"] if components else ["pred", *[qname(v) for v in q]]
        )
        for name, m in self.spec.models.items():
            if future.is_empty():
                break
            if isinstance(m, BaseNamedModel):
                if not components and all(k in predictions for k in m.members):
                    frame = pl.concat([predictions[k] for k in m.members])
                    predictions[name] = self.combine_members(name, m, frame, p)
                continue
            fits = self._fits[name]
            frames = [
                fit.predict(p, n, q, update, components, where=where, future=future)
                for fit in fits
                if fit.keys is None
                or where is None
                or not fit.keys.join(
                    future.select(p.keys), on=p.keys, how="semi", nulls_equal=True
                ).is_empty()
            ]
            if not frames:
                continue
            raw = pl.concat(frames, how="vertical_relaxed")
            if len(raw) == len(future) and future.select(ids).equals(raw.select(ids)):
                out = raw.hstack(future.select("cutoff", "step"))
            else:
                out = future.join(raw, on=ids, nulls_equal=True, validate="1:1")
            out = out.with_columns(model=pl.lit(name, dtype=pl.Categorical))
            if any(c not in out for c in values):
                raise ValueError(f"{name} did not return the requested columns {values}")
            predictions[name] = out.select(
                *ids,
                "model",
                "cutoff",
                pl.col("step").cast(pl.UInt32),
                pl.col(*values).cast(pl.Float64),
            )
        if not predictions:
            return future.head(0).select(
                *ids,
                pl.lit(None, dtype=pl.Categorical).alias("model"),
                "cutoff",
                "step",
                *[pl.lit(None, dtype=pl.Float64).alias(c) for c in values],
            )
        return pl.concat(list(predictions.values()))

    def combine_members(
        self, name: str, model: BaseNamedModel, frame: pl.DataFrame, panel: Panel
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
    def _limit(
        self, pred: pl.DataFrame, p: Panel, where: pl.Expr | None, sink: None
    ) -> pl.DataFrame: ...
    @overload
    def _limit(
        self, pred: pl.DataFrame, p: Panel, where: pl.Expr | None, sink: str | Path | None
    ) -> Frame: ...
    def _limit(
        self, pred: pl.DataFrame, p: Panel, where: pl.Expr | None, sink: str | Path | None
    ) -> Frame:
        if where is not None:
            selected = subset(p, where).frame.select(p.keys).unique().collect()
            pred = pred.join(selected, on=p.keys, how="semi", nulls_equal=True)
        if "level" in pred:
            pred = pred.select(pl.exclude("level"), pl.col("level").cast(pl.Categorical))
        return finish(pred, p, sink)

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
        pushdown = where is not None and independent
        if pushdown:
            p = subset(p, where)
        if sink is not None and independent and not (q and method._path_intervals):
            size = batch_size()
            keys = p.frame.select(p.keys).unique().sort(p.keys).collect()
            if keys.height > size:
                return sink_batches(
                    (
                        self.predict(
                            n, q, data, where=pl.struct(*p.keys).is_in(batch.to_struct().implode())
                        )
                        for batch in keys.iter_slices(size)
                    ),
                    p,
                    sink,
                )
        pred = self.predict_raw(p, n, model_q, data is not None, where=where if pushdown else None)
        pred = self.adjust(pred, p)
        if q and (method._path_intervals or reconcile):
            from .paths import path_quantiles

            paths = self.sample(method.n, h=n, data=data)
            pred = path_quantiles(pred, paths, q)
        elif q:
            pred = method.intervals(self, p, pred, q)
        cols = qcols(pred)
        if len(cols) > 1:
            sorted_values = pl.concat_list(cols).list.sort()
            pred = pred.with_columns(sorted_values.list.get(i).alias(c) for i, c in enumerate(cols))
        return self._limit(pred, p, where, sink)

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
        from .paths import sample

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
                (self._limit(batch, panel, where, None) for batch in batches), panel, sink
            )
        return self._limit(pl.concat(list(batches)), panel, where, None)

    def insample(self) -> pl.DataFrame:
        """Collect one-step predictions with raw observations."""
        p = self._history
        rows = []
        for name, fits in self._fits.items():
            for fit in fits:
                values = fit.insample(p)
                rows.append(
                    values.with_columns(
                        model=pl.lit(name, dtype=pl.Categorical),
                        cutoff=offset(pl.col(p.time), -1, p.freq),
                        step=pl.lit(1, dtype=pl.UInt32),
                    )
                )
        result = pl.concat(rows, how="vertical_relaxed")

        return with_actual(
            result.select(*p.keys, p.time, "model", "cutoff", "step", "pred").sort(
                *p.keys, "model", p.time
            ),
            self.panel,
        )

    def residuals(self) -> pl.DataFrame:
        """Subtract fitted values from observations."""
        return self.insample().with_columns((pl.col("actual") - pl.col("pred")).alias("residual"))

    def importance(self) -> pl.DataFrame:
        """Collect available estimator importances by step."""
        frames = [
            fit.data.importance().with_columns(model=pl.lit(name))
            for name, fits in self._fits.items()
            for fit in fits
            if hasattr(fit.data, "importance")
        ]
        if not frames:
            raise ValueError("importance requires a fitted estimator with feature importances")
        return pl.concat(frames)

    def components(self) -> pl.DataFrame:
        """Decompose predictions into trend, seasonality and regressor contributions."""
        return finish(self.predict_raw(self._history, self.h, (), components=True), self.panel)

    def save(self, path: str | Path) -> None:
        """Write a version-stamped spec, Parquet states and model payloads."""
        from .persistence import save

        save(self, Path(path))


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
    from .persistence import restore

    return restore(Path(path))
