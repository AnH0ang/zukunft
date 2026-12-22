"""Fit named models, their fallbacks and calibration stages in dependency order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from zukunft.evaluation import backtest
from zukunft.models.combined import BaseNamedModel
from zukunft.panel import steps

from .engine import FittedModel
from .reports import fit_report

if TYPE_CHECKING:
    from zukunft.models.dispatch import NamedModel, Trainable

    from .fitted import Fitted


def fit_models(result: Fitted, profile: pl.DataFrame, quantiles: tuple[float, ...]) -> None:
    """Train eligible series first, then calibrate against held-out forecasts."""
    spec, history = result.spec, result._history
    threshold = steps(spec.min_history or 0, history.freq)
    short = profile.filter(pl.col("length") < threshold).select(history.keys)
    regular = profile.filter(pl.col("length") >= threshold).select(history.keys)

    for name, model in spec.models.items():
        if isinstance(model, BaseNamedModel):
            if spec.fallback is None and not short.is_empty():
                result._reports.append(fit_report(short, name, model, "skipped", "min_history"))
            eligible = regular if spec.fallback is None else profile.select(history.keys)
            if not eligible.is_empty():
                _fit_combination(result, name, model, eligible)
            continue

        result._fits[name] = []
        if not short.is_empty():
            _substitute(result, name, short, "min_history", quantiles)
        if not regular.is_empty():
            _train(result, name, model, regular, quantiles, all_series=short.is_empty())

    for stage, inner, schedule in spec.calibrations(result.h):
        forecasts = backtest(inner, result.panel, schedule).drop_nulls(["actual", "pred"])
        result.state[stage.kind] = stage.fit(forecasts, history)


def _fit_combination(result: Fitted, name: str, model: NamedModel, keys: pl.DataFrame) -> None:
    result._reports.append(fit_report(keys, name, model))
    if not model.learned:
        return
    inner, schedule = model.calibration(result.spec, result.h)
    forecasts = backtest(inner, result.panel, schedule)
    members = forecasts.filter(pl.col("model").is_in(model.members))
    state = model.fit_members(members, result.panel)
    if isinstance(state, pl.DataFrame):
        result.state[name] = state
    else:
        result._meta[name] = state


def _train(
    result: Fitted,
    name: str,
    model: Trainable,
    keys: pl.DataFrame,
    quantiles: tuple[float, ...],
    *,
    all_series: bool,
) -> None:
    try:
        fit = FittedModel.train(
            model, result._history, result.h, quantiles, None if all_series else keys
        )
    except Exception:
        if result.spec.fallback is None:
            raise
    else:
        _record(result, name, fit, keys)
        return

    # Retry separately so one failure cannot replace neighboring series.
    for series in keys.iter_slices(1):
        try:
            fit = FittedModel.train(model, result._history, result.h, quantiles, series)
        except Exception as error:
            _substitute(result, name, series, str(error), quantiles)
        else:
            _record(result, name, fit, series)


def _substitute(
    result: Fitted, name: str, keys: pl.DataFrame, reason: str, quantiles: tuple[float, ...]
) -> None:
    fallback = result.spec.fallback
    if fallback is None:
        report = fit_report(keys, name, result.spec.models[name], "skipped", reason)
    else:
        fit = FittedModel.train(fallback, result._history, result.h, quantiles, keys)
        result._fits[name].append(fit)
        report = fit_report(keys, name, fallback, "fallback", reason)
    result._reports.append(report)


def _record(result: Fitted, name: str, fit: FittedModel, keys: pl.DataFrame) -> None:
    result._fits[name].append(fit)
    result._reports.append(fit_report(keys, name, fit.model, states=fit.states))
    frames = {f"{name}.{stage}": state for stage, state in fit.states.items()}
    if isinstance(fit.data, pl.DataFrame):
        frames[name] = fit.data
    for key, frame in frames.items():
        if key in result.state:
            frame = pl.concat([result.state[key], frame], how="diagonal_relaxed")
        result.state[key] = frame
