"""Lightning windows, scaling, losses and prediction for neural forecasters."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import lightning.pytorch as L
import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.distributions import Poisson
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .._utils import qname
from ..panel import Panel, Roles, steps
from ._fusion import TemporalFusion
from ._losses import _distribution, _location_scale, _normalize, _objective, _positive
from ._networks import _Basis, architecture
from ._sequence import Autoregression, DenseTemporal, Perceptron
from .neural import _DIST, _QUANTILE, HINT, MLP, NBEATS, NHITS, TFT, DeepAR, Neural, PatchTST, TiDE

_CONTEXT = (TemporalFusion, Autoregression, DenseTemporal, Perceptron)


class _Module(L.LightningModule):
    levels: Tensor

    def __init__(
        self,
        m: Neural,
        c: int,
        h: int,
        s: int,
        inputs: int,
        levels: tuple[float, ...],
        roles: tuple[int, int, int] = (0, 0, 0),
    ):
        super().__init__()
        self.spec = m
        self.c, self.h = c, h
        self.limits: tuple[int, ...] = ()
        self.register_buffer("levels", torch.tensor(levels))
        self.implicit = "implicit" in m.loss
        outputs = {
            "normal": 2,
            "student_t": 3,
            "negative_binomial": 2,
            "gmm": 9,
            "pmm": 6,
            "nbmm": 9,
        }
        d = outputs.get(m.loss, len(levels) if m.loss in _QUANTILE else 1)
        if self.implicit:
            self.embedding = nn.Linear(16, c)
            d = 1
        self.role_sizes = roles if inputs else (0, 0, 0)
        self.net = architecture(m, c, h, d, s, self.role_sizes)
        if isinstance(self.net, _CONTEXT):
            inputs = 0
        self.proj = nn.Linear(inputs, 1) if inputs else None
        self.future = nn.Linear(inputs, d) if inputs else None
        if m.scaler == "revin":
            self.gain = nn.Parameter(torch.ones(1, s, 1))
            self.bias = nn.Parameter(torch.zeros(1, s, 1))
        if isinstance(m, HINT) and m.reconciliation is not None:
            self.register_buffer("project", torch.as_tensor(m.reconciliation, dtype=torch.float32))

    def configure_optimizers(self) -> Any:
        optimizer = torch.optim.Adam(self.parameters(), lr=self.spec.learning_rate, fused=True)
        if not self.spec.num_lr_decays:
            return optimizer
        stride = max(1, self.spec.max_updates // self.spec.num_lr_decays)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=stride, gamma=0.5)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_fit_start(self) -> None:
        # Keep the sampling stream independent of the number of initialized weights.
        torch.manual_seed(self.spec.seed)

    def _window_scale(self, x: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
        # Standardization uses a masked reduction over a full training window.
        # Pad the forecast region instead of reading targets, even during fitting.
        if self.spec.scaler == "standard":
            h = 1 if isinstance(self.net, Autoregression) and self.training else self.h
            valid = mask if mask is not None else torch.ones_like(x)
            x, mask = F.pad(x, (0, h)), F.pad(valid, (0, h))
        return _location_scale(x, self.spec.scaler, mask)

    def forward(
        self,
        past: Tensor,
        cov: Tensor,
        levels: Tensor | None = None,
        mask: Tensor | None = None,
        scaled: bool = False,
    ) -> Tensor:
        c = past.size(-1)
        loss = self.spec.loss
        center, scale = self._window_scale(past, mask)
        x = _normalize(past, center, scale, self.spec.scaler)
        if self.spec.scaler == "revin":
            x = x * self.gain + self.bias
        if self.proj is not None:
            x = x + self.proj(cov[..., :c, :]).squeeze(-1)
        if self.implicit:
            q = self.levels if levels is None else levels
            basis = torch.arange(16, device=x.device) * torch.pi
            latent = F.relu(self.embedding(torch.cos(q[:, None] * basis)))
            tiled = x.unsqueeze(0) * (1 + latent[:, None, None, :])
            values = tiled.flatten(0, 1)
            if isinstance(self.net, _CONTEXT):
                predicted = self.net(values, None, cov.repeat(len(q), 1, 1, 1))
            else:
                predicted = self.net(values)
            out = predicted.reshape(len(q), *x.shape[:2], -1).movedim(0, -1)
        elif isinstance(self.net, _CONTEXT):
            out = self.net(x, mask, cov)
        elif isinstance(self.net, _Basis):
            out = self.net(x, mask)
        else:
            out = self.net(x)
        if self.future is not None:
            out = out + self.future(cov[..., c:, :])
        if self.spec.scaler == "revin":
            out = (out - self.bias.unsqueeze(-1)) / self.gain.unsqueeze(-1).clamp_min(1e-5)
        if not scaled:
            if self.spec.scaler == "invariant":
                out = out.clamp(-12, 12).sinh()
            elif self.spec.scaler == "minmax1":
                out = (out + 1) * 0.5
        shift = center.unsqueeze(-1)
        unit = scale.unsqueeze(-1)
        if loss == "isqf":
            out = torch.cat([out[..., :1], _positive(out[..., 1:])], dim=-1).cumsum(-1)
        if loss == "normal":
            mean, std = out.unbind(-1)
            return torch.stack((mean * scale + center, (F.softplus(std) + 0.2) * scale), -1)
        if loss == "student_t":
            df, mean, std = out.unbind(-1)
            return torch.stack(
                (mean * scale + center, (F.softplus(std) + 0.1) * scale, 3 + F.softplus(df)), -1
            )
        if loss in ("tweedie", "poisson", "negative_binomial"):
            return torch.cat(
                [_positive(out[..., :1] * unit + shift), _positive(out[..., 1:])], dim=-1
            )
        if loss in ("gmm", "pmm", "nbmm"):
            means = out[..., 3:6] * unit + shift
            widths = _positive(out[..., 6:])
            return torch.cat(
                [
                    out[..., :3],
                    means if loss == "gmm" else _positive(means),
                    widths * unit if loss == "gmm" else widths,
                ],
                -1,
            )
        return out if scaled else out * unit + shift

    def _loss(self, batch: Sequence[Tensor]) -> Tensor:
        x, cov, y, *masks = batch
        hist, target = masks if masks else (None, None)
        levels = torch.rand_like(self.levels) if self.implicit and self.training else self.levels
        scaled = self.spec.loss not in _DIST
        pred = self(x, cov, levels, hist, scaled)
        if scaled:
            shift, scale = self._window_scale(x, hist)
            y = _normalize(y, shift, scale, self.spec.scaler)
            x = _normalize(x, shift, scale, self.spec.scaler)
        return _objective(self.spec.loss, pred, y, x, levels, target)

    def training_step(self, batch: Sequence[Tensor], batch_idx: int) -> Tensor:
        if len(batch) == 1:
            horizon = 1 if isinstance(self.net, Autoregression) else self.h
            batch = _draw_windows(batch[0], self.c, horizon, self.spec.batch_size, self.limits)
        return self._loss(batch)

    def validation_step(self, batch: tuple[Tensor, Tensor, Tensor], batch_idx: int) -> None:
        self.log("validation", self._loss(batch), batch_size=len(batch[0]))

    def decode(self, output: Tensor, qs: Sequence[float], draw: bool = False) -> Tensor:
        loss = self.spec.loss
        if loss in _QUANTILE:
            levels = [round(float(q), 4) for q in self.levels]
            if not set(qs) <= set(levels):
                raise ValueError("Neural quantile loss requires fitting the requested levels")
            point = min(range(len(levels)), key=lambda i: abs(levels[i] - 0.5))
            result = output[..., [point, *[levels.index(q) for q in qs]]]
        elif loss in _DIST:
            mu = output[..., 0]
            law: Any = None
            if loss == "tweedie":
                # Compound Poisson with unit dispersion and variance power 1.5.
                point = mu

                def sample(count: int) -> Tensor:
                    n = Poisson(2 * mu.sqrt()).sample((count,))
                    return torch.where(
                        n > 0, torch.distributions.Gamma(n.clamp_min(1), 2 / mu.sqrt()).sample(), 0
                    )
            else:
                law = _distribution(loss, output)
                point = law.mean

                def sample(count: int) -> Tensor:
                    return law.sample((count,))

            if draw:
                result = sample(1)[0].unsqueeze(-1)
            elif qs:
                levels = output.new_tensor(qs)
                if loss == "normal":
                    q = law.icdf(levels[:, None, None, None])
                elif loss in ("student_t", "poisson", "negative_binomial"):
                    from scipy import stats

                    pars = output.detach().cpu().numpy()
                    p = np.asarray(qs)[:, None, None, None]
                    if loss == "student_t":
                        quant = stats.t.ppf(p, pars[..., 2], loc=pars[..., 0], scale=pars[..., 1])
                    elif loss == "poisson":
                        quant = stats.poisson.ppf(p, pars[..., 0])
                    else:
                        quant = stats.nbinom.ppf(
                            p, pars[..., 1], pars[..., 1] / (pars[..., 0] + pars[..., 1])
                        )
                    q = torch.as_tensor(quant, device=output.device, dtype=output.dtype)
                else:
                    q = torch.quantile(sample(1024), levels, dim=0)
                result = torch.cat([point.unsqueeze(-1), q.movedim(0, -1)], dim=-1)
            else:
                result = point.unsqueeze(-1)
        else:
            if qs:
                raise ValueError("Point losses cannot supply native quantiles")
            result = output
        if hasattr(self, "project"):
            result = torch.einsum("ij,bjhq->bihq", self.project, result)
        return result


@dataclass
class _Windows:
    past: Tensor
    cov: Tensor
    target: Tensor
    rows: pl.DataFrame
    starts: Tensor

    def loader(self, m: Neural, mask: Tensor, *, shuffle: bool) -> DataLoader:
        return DataLoader(
            TensorDataset(self.past[mask], self.cov[mask], self.target[mask]),
            batch_size=m.batch_size,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(m.seed),
        )


def _frames(m: Neural, p: Panel, h: int, train: bool) -> tuple[pl.DataFrame, list[str]]:
    cols = list(m.inputs(p)[1:])
    frame = p._indexed().filter(pl.col("__step") <= (0 if train else h))
    if "_zk_flag" not in p.frame.collect_schema():
        frame = frame.with_columns(pl.lit(False).alias("_zk_flag"))
    return frame.select(*p.keys, p.time, p.target, *cols, "_zk_flag", "__step").collect(), cols


def _column(group: pl.DataFrame, name: str, levels: dict[str, list[Any]]) -> np.ndarray:
    values = group[name]
    if name in levels:
        categories = levels[name]
        values = values.replace_strict(categories, list(range(len(categories))), default=None)
    return values.cast(pl.Float32).fill_null(0).to_numpy()


def _limits(p: Panel, c: int, h: int, cols: list[str]) -> tuple[int, ...]:
    return tuple(
        max(0, c - p.delay.get(name, 0)) if name in p.observed else c + p.lead.get(name, h)
        for name in cols
    )


def _series(
    frame: pl.DataFrame, p: Panel, cols: list[str], levels: dict[str, list[Any]], h: int
) -> TensorDataset:
    """Right-align unequal histories and reserve room for partially observed horizons."""
    groups = frame.partition_by(p.keys, maintain_order=True)
    t = max(map(len, groups))
    series = np.zeros((len(groups), t + h, 2 + len(cols)), dtype=np.float32)
    for i, group in enumerate(groups):
        block = series[i, t - len(group) : t]
        values = group[p.target].cast(pl.Float32).to_numpy()
        valid = np.isfinite(values) & ~group["_zk_flag"].fill_null(False).to_numpy()
        block[valid, 0] = values[valid]
        block[:, 1] = valid
        for j, name in enumerate(cols, 2):
            block[:, j] = _column(group, name, levels)
    return TensorDataset(torch.from_numpy(series))


def _draw_windows(
    series: Tensor, c: int, h: int, count: int, limits: tuple[int, ...]
) -> tuple[Tensor, ...]:
    """Sample from valid starts, preserving masks for truncated input and output."""
    windows = series.unfold(1, c + h, 1)
    available = windows[:, :, 1]
    row, start = torch.where((available[:, :, :c].sum(-1) > 0) & (available[:, :, c:].sum(-1) > 0))
    n = len(row)
    if n < count:
        choice = torch.randint(n, (count,), device=series.device)
    else:
        choice = torch.randperm(n, device=series.device)[:count]
    data = windows[row[choice], start[choice]]
    y, mask = data[:, :1], data[:, 1:2]
    cov = data[:, None, 2:].transpose(-1, -2)
    for j, end in enumerate(limits):
        cov[:, :, end:, j] = 0
    return y[..., :c], cov, y[..., c:], mask[..., :c], mask[..., c:]


def _windows(
    m: Neural,
    p: Roles,
    frame: pl.DataFrame,
    cols: list[str],
    levels: dict[str, list[Any]],
    c: int,
    h: int,
    train: bool,
    limits: tuple[int, ...],
) -> _Windows:
    ids = [*p.keys, p.time]
    chunks = []
    for group in frame.partition_by(p.keys, maintain_order=True):
        if not train:
            group = group.tail(c + h)
        if len(group) < c + h:
            raise ValueError(
                f"{type(m).__name__} needs context={c} plus h={h} rows per series, shorten context"
            )
        y = group[p.target].cast(pl.Float32).to_numpy()
        windows = np.lib.stride_tricks.sliding_window_view(y, c + h)
        x = windows[:, :c]
        labels = windows[:, c:]
        mask = np.isfinite(x).all(1)
        if train:
            flags = group["_zk_flag"].fill_null(False).to_numpy()
            mask &= np.isfinite(labels).all(1) & ~np.lib.stride_tricks.sliding_window_view(
                flags, h
            )[c:].any(1)
        if not mask.any():
            raise ValueError("No complete neural windows, impute missing data or shorten context")
        aux = []
        for name, end in zip(cols, limits, strict=True):
            values = _column(group, name, levels)
            data = np.lib.stride_tricks.sliding_window_view(values, c + h).copy()
            data[:, end:] = 0
            aux.append(data)
        cov = np.stack(aux, axis=-1) if cols else np.zeros((len(x), c + h, 0), dtype=np.float32)
        row = group.slice(c, len(x)).filter(pl.Series(mask))
        chunks.append((x[mask], cov[mask], labels[mask], row))
    if m.multivariate:
        aligned = chunks[0][-1][p.time]
        if any(not aligned.equals(row[p.time]) for *_, row in chunks):
            raise ValueError("Multivariate models require aligned series and training windows")

    def tensor(i: int) -> Tensor:
        values = [a[i] for a in chunks]
        arr = np.stack(values, 1) if m.multivariate else np.concatenate(values)[:, None]
        return torch.as_tensor(arr, dtype=torch.float32)

    rows = pl.concat([a[-1] for a in chunks])
    starts = (chunks[0][-1] if m.multivariate else rows)["__step"].to_numpy()
    return _Windows(tensor(0), tensor(1), tensor(2), rows.select(ids), torch.tensor(starts))


class _Best(L.Callback):
    def __init__(self) -> None:
        self.loss = float("inf")
        self.updates = 0
        self.state: dict[str, Tensor] = {}

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        score = float(trainer.callback_metrics["validation"])
        if score < self.loss:
            self.loss = score
            self.updates = trainer.global_step
            self.state = deepcopy(pl_module.state_dict())


@dataclass
class FittedNetwork:
    """Trained weights, feature encoding and one-step fitted values."""

    network: _Module
    h: int
    c: int
    ids: pl.DataFrame
    categories: dict[str, list[Any]]
    history: pl.DataFrame
    roles: Roles
    cols: list[str]

    @torch.inference_mode()
    def insample(self) -> pl.DataFrame:
        # Generate the potentially much larger panel of fitted windows only
        # on demand. State retains one compact copy of the training columns.
        m = self.network.spec
        w = _windows(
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
        return self._forecast(panel, h, quantiles or (), None)

    def draw(self, panel: Panel, h: int, seed: int) -> pl.DataFrame:
        if self.network.spec.loss not in _DIST:
            raise ValueError("Native neural sampling requires a distribution loss")
        return self._forecast(panel, h, (), seed)

    @torch.inference_mode()
    def _forecast(
        self, panel: Panel, h: int, qs: Sequence[float], seed: int | None
    ) -> pl.DataFrame:
        if h > self.h:
            raise ValueError("Requested h exceeds trained neural horizon")
        m = self.network.spec
        frame, cols = _frames(m, panel, h, False)
        if m.multivariate and not self.ids.equals(
            frame.select(panel.keys).unique(maintain_order=True)
        ):
            raise ValueError("Multivariate models require exactly the series used during fit")
        windows = _windows(
            m,
            panel.roles,
            frame,
            cols,
            self.categories,
            self.c,
            h,
            False,
            _limits(panel, self.c, h, cols),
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
    c = steps(m.context, panel.freq)
    frame, cols = _frames(m, panel, h, True)
    levels = {
        col: frame[col].drop_nulls().unique().sort().to_list()
        for col in cols
        if not frame.schema[col].is_numeric()
    }
    limits = _limits(panel, c, h, cols)
    windows = _windows(m, panel.roles, frame, cols, levels, c, h, True, limits)
    if m.loss in ("poisson", "negative_binomial", "nbmm", "pmm", "tweedie"):
        if (windows.target < 0).any() or (
            m.loss != "tweedie" and not windows.target.equal(windows.target.round())
        ):
            raise ValueError(
                f"{m.loss} requires non-negative targets and count losses require integers"
            )
    all_rows = torch.ones(len(windows.past), dtype=torch.bool)
    levels_q = tuple(sorted(qs)) or (0.5,)

    def train(updates: int, holdout: int = 0) -> tuple[_Module, int]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(m.seed)
            roles = (len(panel.static), len(panel.known), len(panel.observed))
            module = _Module(m, c, h, windows.past.size(1), len(cols), levels_q, roles)
            module.limits = limits
            validation = None
            train_rows = all_rows
            callbacks: list[L.Callback] = []
            best = _Best()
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
            if isinstance(m, (NHITS, NBEATS, PatchTST, TFT, MLP, TiDE, DeepAR)):
                data = frame.filter(pl.col("__step") <= -(holdout + gap)) if holdout else frame
                series = _series(data, panel, cols, levels, h)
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
