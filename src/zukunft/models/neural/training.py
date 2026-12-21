"""Train neural forecasts on chronological windows and retain fitted state."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import lightning.pytorch as L
import polars as pl
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ...base.frames import qname
from ...panel import Panel, Roles, steps
from .base import _DIST, Neural
from .module import ForecastModule
from .windows import collect_series, input_limits, make_windows, prepare_frames


class BestCheckpoint(L.Callback):
    """Keep the weights and update count at the lowest validation loss."""

    def __init__(self) -> None:
        self.loss = float("inf")
        self.updates = 0
        self.state: dict[str, Tensor] = {}

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Copy the model state when the validation loss improves."""
        score = float(trainer.callback_metrics["validation"])
        if score < self.loss:
            self.loss = score
            self.updates = trainer.global_step
            self.state = deepcopy(pl_module.state_dict())


@dataclass
class FittedNetwork:
    """Trained weights, feature encoding and one-step fitted values."""

    network: ForecastModule
    h: int
    c: int
    ids: pl.DataFrame
    categories: dict[str, list[Any]]
    history: pl.DataFrame
    roles: Roles
    cols: list[str]

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Rebuild obsolete encoders embedded in saved combinations from their weights."""
        vars(self).update(state)
        old = self.network
        # The legacy reader uses a plain Module to retain the old encoder's tensors.
        if type(old.net) is torch.nn.Module:
            self.network = ForecastModule.from_weights(
                old.spec,
                self.c,
                self.h,
                len(self.ids) if old.spec.multivariate else 1,
                old.role_sizes,
                old.limits,
                old.state_dict(),
            )

    @torch.inference_mode()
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
            self.network.limits,
        )
        predictions = []
        for past, cov, _ in w.loader(m, torch.ones(len(w.past), dtype=torch.bool), shuffle=False):
            predictions.append(self.network.decode(self.network(past, cov), ())[..., 0, 0])
        values = torch.cat(predictions).T.flatten().double().numpy()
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

    @torch.inference_mode()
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
        cov = F.pad(windows.cov, (0, 0, 0, self.h - h))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(m.seed if seed is None else seed)
            raw = self.network(windows.past, cov)
            rows = self.network.decode(raw, qs, seed is not None)[..., :h, :].reshape(
                -1, len(qs) + 1
            )
        ids = frame.filter(pl.col("__step") > 0).select(*panel.keys, panel.time)
        names = ["pred", *[qname(q) for q in qs]]
        return ids.hstack(pl.DataFrame(rows.cpu().double().numpy(), schema=names, orient="row"))


def fit_network(m: Neural, panel: Panel, h: int, qs: tuple[float, ...]) -> FittedNetwork:
    """Train on panel history and optionally refit for the selected update count."""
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
            m.loss != "tweedie" and not windows.target.equal(windows.target.round())
        ):
            raise ValueError(
                f"{m.loss} requires non-negative targets and count losses require integers"
            )
    all_rows = torch.ones(len(windows.past), dtype=torch.bool)
    levels_q = tuple(sorted(qs)) or (0.5,)

    def train(updates: int, holdout: int = 0) -> tuple[ForecastModule, int]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(m.seed)
            roles = (len(panel.static), len(panel.known), len(panel.observed))
            module = ForecastModule(m, c, h, windows.past.size(1), len(cols), levels_q, roles)
            module.limits = limits
            validation = None
            train_rows = all_rows
            callbacks: list[L.Callback] = []
            best = BestCheckpoint()
            gap = 0
            if holdout:
                gap = steps(m.early_stopping.gap, panel.freq)
                train_rows = windows.starts + h - 1 <= -(holdout + gap)
                valid = windows.starts > -holdout
                if not valid.any() or not train_rows.any():
                    raise ValueError(
                        "early_stopping needs windows on each side of the holdout, check context and h"
                    )
                validation = windows.loader(m, valid, shuffle=False)
                callbacks = [best, L.callbacks.EarlyStopping("validation", patience=5)]
            if m._sample_windows:
                data = frame.filter(pl.col("__step") <= -(holdout + gap)) if holdout else frame
                series = collect_series(data, panel, cols, levels, h)
                loader = DataLoader(series, batch_size=m.series_batch_size, shuffle=True)
            else:
                loader = windows.loader(m, train_rows, shuffle=True)
            device = "gpu" if m.device == "cuda" else m.device
            trainer = L.Trainer(
                max_steps=updates,
                accelerator=device,
                devices=1,
                logger=False,
                enable_checkpointing=False,
                enable_model_summary=False,
                enable_progress_bar=False,
                callbacks=callbacks,
                num_sanity_val_steps=0,
                val_check_interval=min(len(loader), updates),
                limit_val_batches=1.0 if holdout else 0,
            )
            trainer.fit(module, loader, validation)
            if holdout:
                if not best.state:
                    raise ValueError(
                        "No finite validation loss, check the neural inputs and learning rate"
                    )
                module.load_state_dict(best.state)
                updates = best.updates
            return module.cpu().eval(), updates

    holdout = steps(m.early_stopping.h, panel.freq) if m.early_stopping is not None else 0
    network, updates = train(m.max_updates, holdout)
    if holdout and m.refit_full:
        network, _ = train(updates)
    return FittedNetwork(
        network,
        h,
        c,
        frame.select(panel.keys).unique(maintain_order=True),
        levels,
        frame,
        panel.roles,
        cols,
    )
