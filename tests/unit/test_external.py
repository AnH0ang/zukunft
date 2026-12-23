"""Optional estimators validate their configuration without importing a runtime."""

import polars as pl
import pytest

import zukunft as zk
from zukunft.models.external import statsmodels


@pytest.mark.parametrize(
    "model,kwargs,error",
    [
        (zk.models.SARIMAX, {"order": (1, 0)}, "3 nonnegative"),
        (zk.models.SARIMAX, {"seasonal_order": (1, 0, 0, 0)}, "period"),
        (zk.models.ARDL, {"lags": 1.5}, "integer"),
        (zk.models.DynamicFactor, {"factor_order": True}, "integer"),
        (zk.models.UnobservedComponents, {"seasonal": 0}, "integer"),
        (zk.models.STLForecast, {"season": 2.5}, "integer"),
        (zk.models.ARDL, {"causal": True}, "order"),
        (zk.models.ARDL, {"order": 2}, "known"),
        (zk.models.VARMAX, {"order": (0, 0)}, "positive"),
        (zk.models.Sktime, {"forecaster": object()}, "forecaster"),
    ],
)
def test_bad_configuration(model, kwargs, error):
    with pytest.raises((ValueError, TypeError), match=error):
        model(**kwargs)


def test_optional_import_and_input_checks(monkeypatch):
    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(statsmodels, "import_module", missing)
    frame = pl.DataFrame({"id": "a", "t": range(5), "y": range(5), "x": "text"})
    p = zk.Panel(frame, keys="id", time="t", target="y", freq="1i", known="x")
    model = zk.models.SARIMAX()
    with pytest.raises(ImportError, match=r"zukunft\[statsmodels\]"):
        zk.Forecaster({"m": model}).fit(p, 2)
    with pytest.raises(ValueError, match=r"panel\.known"):
        model.replace(known="absent").inputs(p)
    with pytest.raises(ValueError, match="numeric"):
        model.replace(known="x").inputs(p)
    with pytest.raises(ValueError, match="finite target"):
        zk.Forecaster({"m": model}).fit(
            p.replace(frame=frame.with_columns(y=pl.lit(float("inf")))), 2
        )


def test_standalone_fit_checks_roles_and_rejects_flagged_history():
    p = zk.datasets.synthetic(n_series=2, length=20, h=2).train
    observed = p.replace(frame=p.frame.with_columns(x=pl.col("y")), observed="x")
    with pytest.raises(ValueError, match=r"panel\.known"):
        zk.models.ARDL(known="x").fit(observed, 2)
    for model in (zk.models.SARIMAX(), zk.models.VARMAX()):
        fc = zk.Forecaster(
            {"m": model}, preprocessing=[zk.preprocessing.censor(when=pl.col("y") > 0)]
        )
        with pytest.raises(ValueError, match="unflagged"):
            fc.fit(p, 2)


@pytest.mark.parametrize("shape", [(2, 3), (6,)])
def test_wrong_shape_cannot_reassign_the_series(shape):
    import numpy as np

    from zukunft.models.external.base import Window

    dates = pl.Series("time", [1, 2, 3])
    window = Window(pl.DataFrame({"id": ["a", "b"]}), dates, np.ones((3, 2)), None)
    with pytest.raises(ValueError, match="shape"):
        window.rows(dates, {"pred": np.ones(shape)})
