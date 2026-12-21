"""Train neural forecasts on chronological windows and retain fitted state."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import Any

import jax
import numpy as np
import optax
import polars as pl
from attrs import define
from jax import random

from ...base.frames import qname
from ...panel import Panel, Roles, steps
from .base import _DIST, Neural
from .module import ForecastModule, build_module
from .windows import (
    Windows,
    collect_series,
    draw_windows,
    input_limits,
    make_windows,
    prepare_frames,
)


@define(eq=False)
class FittedNetwork:
    """Trained Flax variables, feature encoding and window metadata."""

    network: ForecastModule
    variables: dict[str, Any]
    limits: tuple[int, ...]
    h: int
    c: int
    ids: pl.DataFrame
    categories: dict[str, list[Any]]
    history: pl.DataFrame
    roles: Roles
    cols: list[str]

    @cached_property
    def _apply(self):
        return jax.jit(self.network.apply)

    def insample(self) -> pl.DataFrame:
        """Rebuild training windows and return each first-step prediction."""
        m = self.network.spec
        w = make_windows(
            m,
            self.roles,
            self.history,
            self.cols,
            self.categories,
            self.c,
            self.h,
            True,
            self.limits,
        )
        predictions = []
        with jax.default_device(jax.devices("cpu")[0]):
            for past, cov, _ in w.batches(np.arange(len(w.past)), m.batch_size):
                output = self._apply(self.variables, past, cov)
                predictions.append(self.network.decode(output, ())[..., 0, 0])
        values = np.concatenate(predictions).T.flatten().astype(np.float64)
        return w.rows.with_columns(pl.Series("pred", values))

    def predict(
        self, panel: Panel, h: int, quantiles: Sequence[float] | None = None
    ) -> pl.DataFrame:
        """Forecast the requested steps and optional quantiles for each series."""
        return self.forecast(panel, h, quantiles or (), None)

    def draw(self, panel: Panel, h: int, seed: int) -> pl.DataFrame:
        """Sample one path per series from the fitted distribution."""
        if self.network.spec.loss not in _DIST:
            raise ValueError("Native neural sampling requires a distribution loss")
        return self.forecast(panel, h, (), seed)

    def forecast(self, panel: Panel, h: int, qs: Sequence[float], seed: int | None) -> pl.DataFrame:
        """Decode the latest windows and attach each result to its future timestamp."""
        if h > self.h:
            raise ValueError("Requested h exceeds trained neural horizon")
        m = self.network.spec
        frame, cols = prepare_frames(m, panel, h, False)
        if m.multivariate and not self.ids.equals(
            frame.select(panel.keys).unique(maintain_order=True)
        ):
            raise ValueError("Multivariate models require exactly the series used during fit")
        windows = make_windows(
            m,
            panel.roles,
            frame,
            cols,
            self.categories,
            self.c,
            h,
            False,
            input_limits(panel, self.c, h, cols),
        )
        cov = np.pad(windows.cov, ((0, 0), (0, 0), (0, self.h - h), (0, 0)))
        with jax.default_device(jax.devices("cpu")[0]):
            raw = self._apply(self.variables, windows.past, cov)
            rows = self.network.decode(raw, qs, seed)[..., :h, :].reshape(-1, len(qs) + 1)
        ids = frame.filter(pl.col("__step") > 0).select(*panel.keys, panel.time)
        names = ["pred", *[qname(q) for q in qs]]
        return ids.hstack(
            pl.DataFrame(np.asarray(rows, dtype=np.float64), schema=names, orient="row")
        )


def training_batches(
    module: ForecastModule,
    windows: Windows,
    indices: np.ndarray,
    series: np.ndarray | None,
    limits: tuple[int, ...],
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, ...]]:
    """Shuffle complete windows or draw masked windows from each shuffled series batch."""
    m = module.spec
    if series is None:
        yield from windows.batches(rng.permutation(indices), m.batch_size)
    else:
        order = rng.permutation(len(series))
        for i in range(0, len(order), m.series_batch_size):
            batch = series[order[i : i + m.series_batch_size]]
            yield draw_windows(
                batch, module.net.shape.context, module.net.horizon(True), m.batch_size, limits, rng
            )


def train(
    module: ForecastModule,
    windows: Windows,
    limits: tuple[int, ...],
    frame: pl.DataFrame,
    panel: Panel,
    cols: list[str],
    levels: dict[str, list[Any]],
) -> dict[str, Any]:
    """Optimize with Adam, then optionally refit from the same initial variables."""
    m = module.spec
    h = module.net.h
    seed, key = random.split(random.key(m.seed))
    # Keep checkpoint I/O outside tracing, so XLA does not embed a frozen
    # language model as a constant in the initialization executable.
    initialize = module.init if module.net.loads_checkpoint else jax.jit(module.init)
    initial = dict(initialize(seed, windows.past[:1], windows.cov[:1]))
    rate: float | optax.Schedule = m.learning_rate
    if m.num_lr_decays:
        stride = max(1, m.max_updates // m.num_lr_decays)
        rate = optax.exponential_decay(m.learning_rate, stride, 0.5, staircase=True)
    optimizer = optax.adam(rate)

    @jax.jit
    def update(variables, state, batch, step_key):
        dropout, quantile = random.split(step_key)

        def objective(params):
            return module.apply(
                {**variables, "params": params},
                batch,
                training=True,
                method=module.loss,
                rngs={"dropout": dropout, "quantile": quantile},
                mutable=["batch_stats"],
            )

        # Differentiate only the trainable parameters. Return just the
        # changed collections to avoid copying frozen weights at every step.
        params = variables["params"]
        grads, stats = jax.grad(objective, has_aux=True)(params)
        changes, state = optimizer.update(grads, state, params)
        return {**stats, "params": optax.apply_updates(params, changes)}, state

    @jax.jit
    def validation_loss(variables, batch):
        return module.apply(variables, batch, training=False, method=module.loss)

    def run(updates: int, holdout: int = 0) -> tuple[dict[str, Any], int]:
        indices = np.arange(len(windows.past))
        data = frame
        valid = None
        if holdout:
            cutoff = -(holdout + steps(m.early_stopping.gap, panel.freq))
            indices = np.flatnonzero(windows.starts + h - 1 <= cutoff)
            valid = np.flatnonzero(windows.starts > -holdout)
            if not len(valid) or not len(indices):
                raise ValueError(
                    "early_stopping needs windows on each side of the holdout, check context and h"
                )
            data = frame.filter(pl.col("__step") <= cutoff)
        series = collect_series(data, panel, cols, levels, h) if m._sample_windows else None
        rng = np.random.default_rng(m.seed)
        variables = initial
        state = optimizer.init(variables["params"])
        step = stale = 0
        best = None
        lowest = float("inf")
        while step < updates:
            for batch in training_batches(module, windows, indices, series, limits, rng):
                updated, state = update(variables, state, batch, random.fold_in(key, step))
                variables = variables | updated
                step += 1
                if step == updates:
                    break
            if valid is not None:
                score = sum(
                    len(batch[0]) * float(validation_loss(variables, batch))
                    for batch in windows.batches(valid, m.batch_size)
                ) / len(valid)
                if np.isfinite(score) and score < lowest:
                    # JAX updates are immutable, so the best tree needs no deep copy.
                    lowest, best, stale = score, (variables, step), 0
                else:
                    stale += 1
                    if stale >= 5:
                        break
        if not holdout:
            return variables, step
        if best is None:
            raise ValueError("No finite validation loss, check the neural inputs and learning rate")
        return best

    holdout = steps(m.early_stopping.h, panel.freq) if m.early_stopping is not None else 0
    variables, updates = run(m.max_updates, holdout)
    if holdout and m.refit_full:
        variables, _ = run(updates)
    return variables


def fit_network(m: Neural, panel: Panel, h: int, qs: tuple[float, ...]) -> FittedNetwork:
    """Prepare aligned windows and train on the selected JAX device."""
    c = steps(m.context, panel.freq)
    frame, cols = prepare_frames(m, panel, h, True)
    levels = {
        col: frame[col].drop_nulls().unique().sort().to_list()
        for col in cols
        if not frame.schema[col].is_numeric()
    }
    limits = input_limits(panel, c, h, cols)
    windows = make_windows(m, panel.roles, frame, cols, levels, c, h, True, limits)
    if m.loss in ("poisson", "negative_binomial", "nbmm", "pmm", "tweedie"):
        if (windows.target < 0).any() or (
            m.loss != "tweedie" and not np.array_equal(windows.target, windows.target.round())
        ):
            raise ValueError(
                f"{m.loss} requires non-negative targets and count losses require integers"
            )
    roles = (len(panel.static), len(panel.known), len(panel.observed)) if cols else (0, 0, 0)
    module = build_module(m, c, h, windows.past.shape[1], roles, tuple(sorted(qs)) or (0.5,))
    backend = {"auto": None, "cuda": "gpu"}.get(m.device, m.device)
    with jax.default_device(jax.devices(backend)[0]):
        variables = train(module, windows, limits, frame, panel, cols, levels)
    return FittedNetwork(
        module,
        jax.device_put(variables, jax.devices("cpu")[0]),
        limits,
        h,
        c,
        frame.select(panel.keys).unique(maintain_order=True),
        levels,
        frame,
        panel.roles,
        cols,
    )
