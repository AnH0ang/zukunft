"""Adapter tests without downloading weights."""

import pickle
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import pretrained as p
from zukunft.models.pretrained.outputs import prediction_frame


@pytest.fixture
def panel():
    data = pl.DataFrame({"id": ["B"] * 10 + ["A"] * 10, "day": list(range(10)) * 2})
    return zk.Panel(
        data.with_columns(y=pl.col("day")), keys="id", time="day", target="y", freq="1i"
    ).as_of(7)


def test_interpolates_between_checkpoint_quantiles():
    values = prediction_frame([9], [[1, 5, 9]], [0.1, 0.5, 0.9], [0.25, 0.5, 0.75])
    np.testing.assert_allclose(values.row(0), [9, 2.5, 5, 7.5])


def test_rejects_quantiles_outside_checkpoint_range():
    with pytest.raises(ValueError, match="outside checkpoint"):
        prediction_frame([9], [[1, 5, 9]], [0.1, 0.5, 0.9], [0.95])


@pytest.fixture
def timesfm_checkpoint(monkeypatch):
    pytest.importorskip("torch")
    horizons = []

    class Checkpoint:
        @classmethod
        def from_pretrained(cls, checkpoint, *, revision, torch_compile):
            return cls()

        def compile(self, config):
            horizons.append(config.max_horizon)
            self.forecast_config = config

        def forecast(self, inputs, horizon):
            first = np.asarray(inputs)[:, :1]
            return np.repeat(first, horizon, axis=1), np.zeros((len(inputs), horizon, 10))

    backend = SimpleNamespace(TimesFM_2p5_200M_torch=Checkpoint, ForecastConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "timesfm", backend)
    return p.TimesFM("local", context=3, revision="pinned"), horizons


def test_saved_forecaster_reloads_checkpoint_on_prediction(timesfm_checkpoint, panel):
    spec, horizons = timesfm_checkpoint
    fitted = zk.Forecaster({"timesfm": spec}).fit(panel, 2)
    restored = pickle.loads(pickle.dumps(fitted))
    assert horizons == [2]

    pred = restored.predict()

    assert pred["pred"].to_list() == [5.0] * 4
    assert restored.report()["revision"].unique().to_list() == ["pinned"]
    assert horizons == [2, 2]


def test_checkpoint_rejects_incomplete_prediction_grid(timesfm_checkpoint, panel):
    spec, _ = timesfm_checkpoint
    state = spec.fit(panel, 2)
    with pytest.raises(ValueError, match="forecast length"):
        state.predict(panel, 3)


def test_chronos_requires_a_checkpoint():
    with pytest.raises(ValueError, match="checkpoint"):
        p.Chronos("")


def test_timesfm_requires_positive_context():
    with pytest.raises(ValueError, match="context"):
        p.TimesFM("local").replace(context=0)


def test_missing_optional_backend(monkeypatch, panel):
    monkeypatch.setitem(sys.modules, "chronos", None)
    with pytest.raises(ImportError, match=r"zukunft\[chronos\]"):
        p.Chronos("local").fit(panel, 2)
