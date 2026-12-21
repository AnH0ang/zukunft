"""Build aligned series and sample chronological training windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from ...panel import Panel, Roles
from . import Neural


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
