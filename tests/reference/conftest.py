"""Small single-series inputs for statistical model comparisons."""

import polars as pl
import pytest


@pytest.fixture
def series_frames():
    def make_frames(values, h=8):
        n = len(values)
        assert n + h < 100
        history = pl.DataFrame({"id": 1, "t": range(n), "y": values})
        future = pl.DataFrame({"id": 1, "t": range(n, n + h)})
        return history, future

    return make_frames
