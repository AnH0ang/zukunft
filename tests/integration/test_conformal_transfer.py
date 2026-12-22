"""Transferring calibration scores to a series absent from training."""

import polars as pl
import pytest

import zukunft as zk


@pytest.fixture
def panel():
    grid = pl.DataFrame({"id": range(3)}).join(pl.DataFrame({"time": range(16)}), how="cross")
    frame = grid.with_columns(y=pl.col("id") * 100 + pl.col("time"))
    return zk.Panel(frame, keys="id", time="time", target="y", freq="1i")


@pytest.fixture
def training(panel):
    return panel.replace(frame=panel.frame.filter(pl.col("id") != 1))


@pytest.fixture
def forecaster():
    method = zk.uncertainty.conformal(cv=5, by="id", transfer=False)
    return zk.Forecaster({"constant": zk.models.Constant(5)}, uncertainty=method)


def test_new_series_requires_transfer(forecaster, training, panel):
    fitted = forecaster.fit(training, 2, [0.2, 0.8])

    with pytest.raises(ValueError, match="transfer"):
        fitted.predict(data=panel)


def test_new_series_uses_pooled_scores(forecaster, training, panel):
    transfer = forecaster.replace(uncertainty=forecaster.uncertainty.replace(transfer=True))
    fitted = transfer.fit(training, 2, [0.2, 0.8])

    result = fitted.predict(data=panel)

    pooled = forecaster.replace(uncertainty=zk.uncertainty.conformal(cv=5))
    expected = pooled.fit(training, 2, [0.2, 0.8]).predict(data=panel)
    assert result.filter(id=1)["q0.2"].is_finite().to_list() == [True, True]
    assert result.filter(id=1).equals(expected.filter(id=1))
    assert fitted.sample(4, data=panel).height == 24


@pytest.mark.parametrize(
    "method, args", [("predict", ()), ("sample", (2,))], ids=["predict", "sample"]
)
def test_horizon_cannot_exceed_calibration(forecaster, training, method, args):
    fitted = forecaster.fit(training, 2, [0.2, 0.8])

    with pytest.raises(ValueError, match="larger fit horizon"):
        getattr(fitted, method)(*args, h=3)
