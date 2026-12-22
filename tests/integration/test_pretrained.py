"""Checkpoint selection, context and quantile interpolation without downloads."""

import pickle
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.models.pretrained import Chronos, TimesFM
from zukunft.models.pretrained.outputs import prediction_frame


@pytest.mark.parametrize(
    "levels,values",
    [
        pytest.param([0.1, 0.5, 0.9], [1, 5, 9], id="ordered"),
        pytest.param([0.9, 0.1, 0.5], [9, 1, 5], id="unordered"),
    ],
)
def test_checkpoint_interpolates_missing_quantiles(levels, values):
    actual = prediction_frame([9], [values], levels, [0.25, 0.5, 0.75])
    expected = pl.DataFrame({"pred": [9.0], "q0.25": [2.5], "q0.5": [5.0], "q0.75": [7.5]})

    assert_frame_equal(actual, expected, rel_tol=1e-7, abs_tol=0)


@pytest.mark.parametrize("level", [0.05, 0.95])
def test_checkpoint_cannot_extrapolate_quantiles(level):
    with pytest.raises(ValueError, match="outside checkpoint"):
        prediction_frame([9], [[1, 5, 9]], [0.1, 0.5, 0.9], [level])


@pytest.fixture
def panel():
    frame = pl.DataFrame({"id": ["B"] * 10 + ["A"] * 10, "day": list(range(10)) * 2})
    frame = frame.with_columns(y=pl.col("day"))
    return zk.Panel(frame, keys="id", time="day", target="y", freq="1i").as_of(7)


@pytest.fixture
def compiled_horizons(monkeypatch):
    pytest.importorskip("torch")
    horizons = []

    class FirstValue:
        @classmethod
        def from_pretrained(cls, checkpoint, *, revision, torch_compile):
            assert (checkpoint, revision) == ("local", "pinned")
            return cls()

        def compile(self, config):
            self.forecast_config = config
            horizons.append(config.max_horizon)

        def forecast(self, inputs, horizon):
            first = np.asarray(inputs)[:, :1]
            return first.repeat(horizon, axis=1), np.zeros((len(inputs), horizon, 10))

    backend = SimpleNamespace(TimesFM_2p5_200M_torch=FirstValue, ForecastConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "timesfm", backend)
    return horizons


@pytest.fixture
def timesfm(compiled_horizons):
    return TimesFM("local", context=3, revision="pinned")


def test_pickle_reloads_pinned_checkpoint_at_prediction(panel, timesfm, compiled_horizons):
    fitted = zk.Forecaster({"timesfm": timesfm}).fit(panel, h=2)
    restored = pickle.loads(pickle.dumps(fitted))
    assert compiled_horizons == [2]

    forecast = restored.predict()

    # With a cutoff of 7, the three context values are 5, 6, 7.
    assert forecast.select("id", "day", "pred").rows() == [
        ("A", 8, 5),
        ("A", 9, 5),
        ("B", 8, 5),
        ("B", 9, 5),
    ]
    assert restored.report()["revision"].unique().to_list() == ["pinned"]
    assert compiled_horizons == [2, 2]


def test_checkpoint_rejects_missing_forecast_rows(panel, timesfm, compiled_horizons):
    fitted = timesfm.fit(panel, h=2)

    with pytest.raises(ValueError, match="forecast length"):
        fitted.predict(panel, h=3)

    assert compiled_horizons == [2, 3]


def test_chronos_requires_a_checkpoint():
    with pytest.raises(ValueError, match="checkpoint"):
        Chronos("")


def test_timesfm_requires_positive_context():
    with pytest.raises(ValueError, match="context"):
        TimesFM("local").replace(context=0)


def test_missing_chronos_suggests_installation(monkeypatch, panel):
    monkeypatch.setitem(sys.modules, "chronos", None)

    with pytest.raises(ImportError, match=r"zukunft\[chronos\]"):
        Chronos("local").fit(panel, h=2)
