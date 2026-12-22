"""Small panels shared across forecasting workflows."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


@pytest.fixture
def naive():
    return zk.Forecaster({"last": zk.models.Naive()})


@pytest.fixture
def trend_panel():
    """Four series ending at 28, 56, 84 and 112, with slopes 1 through 4."""
    grid = pl.DataFrame({"id": range(4)}).join(pl.DataFrame({"t": range(28)}), how="cross")
    frame = grid.with_columns(y=(pl.col("id") + 1) * (pl.col("t") + 1))
    return zk.Panel(frame, keys="id", time="t", target="y", freq="1i")


@pytest.fixture
def price_panel():
    """Two staggered five-step cycles with prices known two steps ahead."""
    frame = pl.DataFrame(
        {
            "id": [1] * 16 + [2] * 16,
            "t": list(range(16)) * 2,
            "y": [float(i % 5) for i in range(32)],
            "price": list(map(float, range(16))) * 2,
        }
    )
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i", known="price")
    return panel.as_of(13)


@pytest.fixture
def demand():
    """An intermittent series and a linear one with the same prices."""
    frame = pl.DataFrame(
        {
            "id": ["a"] * 12 + ["b"] * 12,
            "t": list(range(12)) * 2,
            "y": [0, 0, 1, 0] * 3 + list(range(12)),
            "price": list(range(1, 13)) * 2,
        }
    )
    return zk.Panel(frame, keys="id", time="t", target="y", freq="1i", known="price")


@pytest.fixture
def synthetic():
    return zk.datasets.synthetic(n_series=5, length=30, h=2)


class MeanRegressor:
    def fit(self, X, y, **kwargs):
        self.mean = np.average(y, weights=kwargs.get("sample_weight"))

    def predict(self, X):
        return np.full(len(X), self.mean)


@pytest.fixture
def mean_regressor():
    return MeanRegressor()


@pytest.fixture
def direct_mean(mean_regressor):
    return zk.Forecaster({"direct": zk.models.Direct(mean_regressor)})
