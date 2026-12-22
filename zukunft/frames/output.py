"""Sort forecasts and stream complete series to Parquet."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, overload
from uuid import uuid4

import polars as pl

from . import Frame
from .batches import series_batches

if TYPE_CHECKING:
    from zukunft.panel import Panel


@overload
def finish(frame: pl.DataFrame, panel: Panel, sink: None = None) -> pl.DataFrame: ...
@overload
def finish(frame: pl.DataFrame, panel: Panel, sink: str | Path | None = None) -> Frame: ...
def finish(frame: pl.DataFrame, panel: Panel, sink: str | Path | None = None) -> Frame:
    """Sort forecast rows and optionally write them as Parquet batches."""
    order = [*panel.keys, "model", "cutoff", panel.time, "fold", "sample", "scenario"]
    result = frame.sort([k for k in order if k in frame])
    if sink is None:
        return result
    return sink_batches([result], panel, sink)


def sink_batches(frames: Iterable[pl.DataFrame], panel: Panel, sink: str | Path) -> pl.LazyFrame:
    """Flush each batch before requesting the next, preserving older scans."""
    directory = Path(sink)
    directory.mkdir(exist_ok=True, parents=True)
    files: list[Path] = []
    prefix = uuid4().hex
    try:
        for frame in frames:
            for batch in series_batches(frame, panel):
                file = directory / f"{prefix}-{len(files):06d}.parquet"
                files.append(file)
                batch.write_parquet(file)
        if not files:
            raise ValueError("backtest requires at least one fold")
        return pl.scan_parquet(files)
    except BaseException:
        for path in files:
            path.unlink(missing_ok=True)
        raise
