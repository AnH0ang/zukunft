"""Lag limits, time units and boundary cases for ARAR and Arps models."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


@pytest.mark.parametrize(
    "model, kwargs, message",
    [
        (zk.models.ARAR(), {"max_lag": 2.5}, "positive integers"),
        (zk.models.ARAR(), {"known": "x"}, "known"),
        (zk.models.ArpsExponential(), {"known": "x"}, "known"),
        (zk.models.ArpsExponential(), {"qi_init": -2}, "qi_init"),
        (zk.models.ArpsExponential(), {"di_init": 0}, "di_init"),
        (zk.models.ArpsHyperbolic(), {"b_init": -1}, "b_init"),
        (zk.models.ArpsHyperbolic(), {"random_state": -1}, "random_state"),
        (zk.models.ArpsHarmonic(), {"anchor": True}, "anchor"),
        (zk.models.ArpsHarmonic(), {"n_samples": 0}, "n_samples"),
        (zk.models.ArpsHarmonic(), {"max_fit_retries": -1}, "max_fit_retries"),
        (zk.models.ArpsHarmonic(), {"base_np": np.nan}, "base_np"),
    ],
)
def test_invalid_settings(model, kwargs, message):
    with pytest.raises(ValueError, match=message):
        model.replace(**kwargs)


def test_arar_short_series_fallback():
    frame = pl.DataFrame({"id": 0, "t": [1, 2, 3], "y": [2, 4, 9]})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    fc = zk.Forecaster({"m": zk.models.ARAR()})
    np.testing.assert_allclose(fc.forecast(panel, 3)["pred"], [5, 5, 5])
    with pytest.raises(ValueError, match="five observations"):
        zk.models.ARAR(safe=False).fit(panel, 3)


def test_harmonic_cumulative_uses_elapsed_days():
    t = np.arange(12) * 0.5
    frame = pl.DataFrame({"id": 1, "t": t, "y": 120 / (1 + 0.2 * t)}).with_columns(
        t=pl.datetime(2020, 1, 1) + pl.duration(hours=pl.col("t") * 24)
    )
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="12h")
    fc = zk.Forecaster({"m": zk.models.ArpsHarmonic(output="cumulative", base_np=12)})
    pred = fc.forecast(panel, 3)
    np.testing.assert_allclose(
        pred["pred"], 12 + 600 * np.log((1 + 0.2 * np.arange(6, 7.5, 0.5)) / 2.2)
    )


def test_arps_nonconvergence_retries_then_uses_initial_curve(monkeypatch):
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(kwargs["p0"])
        raise RuntimeError("iteration limit")

    monkeypatch.setattr("scipy.optimize.curve_fit", fail)
    frame = pl.DataFrame({"id": 1, "t": range(6), "y": 80 * 0.9 ** np.arange(6)})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    model = zk.models.ArpsExponential(random_state=42, max_fit_retries=1)
    with pytest.warns(RuntimeWarning, match="Arps fit failed"):
        pred = zk.Forecaster({"m": model}).forecast(panel, 2, quantiles=[0.1])
    assert len(attempts) == 2
    assert not np.array_equal(*attempts)
    np.testing.assert_allclose(pred["pred"], 80 * 0.9 ** np.arange(6, 8))
    np.testing.assert_allclose(pred["q0.1"], pred["pred"])
