"""Point forecasts from Prophet 1.6.0 with its default MAP optimizer."""

from datetime import date

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.mark.parametrize(
    "variant, expected, tolerance",
    [
        ("linear", [173.97088699, 175.20435222, 176.43781744], 0.0003),
        ("flat", [100.06528155] * 3, 0.00001),
        ("change", [58.25270719, 56.17071074, 54.08871428], 0.003),
        ("weekly", [168.70791883, 163.30600133, 167.31643485], 0.0005),
        ("multiplicative", [158.84805986, 140.86025911, 149.09261395], 0.0007),
        ("regression", [185.20835539, 186.95366744, 181.05282846], 0.0001),
        ("logistic", [59.57444957, 59.63329595, 59.68404803], 0.0001),
        # Monthly data weakly identify high-order annual harmonics. Compare
        # three terms and the automatic ten-term fit separately.
        ("monthly", [173.73084346, 178.45450869, 182.37174873], 0.012),
        ("automatic", [173.69095784, 178.41434665, 182.42044898], 0.66),
    ],
)
def test_prophet(variant, expected, tolerance):
    t = np.arange(63)
    rng = np.random.default_rng(42)
    x = np.cos(t * 0.83)
    y = 100 + 1.23 * t + rng.normal(size=len(t))
    monthly = variant in ("monthly", "automatic")
    weekly = variant in ("weekly", "multiplicative")
    if monthly:
        y += 7 * np.sin(t * np.pi / 6)
    if variant == "flat":
        y -= 1.23 * t
    if variant == "change":
        y -= 3.3 * np.maximum(t - 25, 0)
    if weekly:
        y += np.sin(2 * np.pi * t / 7) * (y * 0.2 if variant == "multiplicative" else 12)
    if variant == "regression":
        y += x * 12.7
    if variant == "logistic":
        y = 60 / (1 + np.exp((27 - t) * 0.15)) + rng.normal(0, 0.1, len(t))
    freq = "1mo" if monthly else "1d"
    dates = pl.date_range(date(2000, 1, 1), date(2006, 1, 1), freq, eager=True).head(63)
    frame = pl.DataFrame({"id": "a", "t": dates, "y": y, "x": x})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq=freq, known="x").as_of(dates[59])
    model = zk.models.Prophet(
        growth=variant if variant in ("logistic", "flat") else "linear",
        cap=60 if variant == "logistic" else None,
        n_changepoints=25 if monthly or variant == "change" else 0,
        yearly_seasonality=3 if variant == "monthly" else "auto",
        weekly_seasonality=weekly,
        seasonality_mode="multiplicative" if variant == "multiplicative" else "additive",
        known="x" if variant == "regression" else (),
    )
    fit = zk.Forecaster({"m": model}).fit(panel, 3)
    pred = fit.predict(quantiles=zk.interval(0.8))
    np.testing.assert_allclose(pred["pred"], expected, atol=tolerance)
    assert (pred["q0.1"] < pred["pred"]).all()
    assert (pred["pred"] < pred["q0.9"]).all()
    assert fit.insample().height == 60


def test_prophet_slope_change_and_seasonality(tmp_path):
    t = np.arange(52)
    y = 20.0 + 2 * t - 3 * np.maximum(t - 24, 0)
    frame = pl.DataFrame({"id": "s", "t": t, "y": y + np.sin(2 * np.pi * t / 5)})
    panel = zk.Panel(frame.reverse(), keys="id", time="t", target="y", freq="1i").as_of(47)
    model = zk.models.Prophet(
        changepoints=[24], weekly_seasonality=False, seasonalities=[(5, 1)], trend_only=True
    )
    fitted = zk.Forecaster({"m": model}).fit(panel, 4)
    pred = fitted.predict(quantiles=[0.1, 0.9])
    np.testing.assert_allclose(pred["pred"], y[-4:], atol=1e-6)
    fitted.save(tmp_path)
    assert_frame_equal(zk.load(tmp_path).predict(quantiles=[0.1, 0.9]), pred)
