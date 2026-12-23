"""Reference reductions from statsmodels 0.15.0 kpss and acorr_ljungbox."""

import numpy as np
import polars as pl
import pytest

from zukunft import ts


@pytest.fixture
def history():
    return pl.DataFrame({"y": [3, 9, 7, 8, 7, 13, 11, 9, 11, 16, 14, 15, 14, 17, 21, 19]})


@pytest.mark.parametrize(
    "regression, nlags, expected",
    [
        ("c", "auto", [0.8286741978719331, 0.01, 1]),
        ("c", "legacy", [0.3814998936622713, 0.08512935618005546, 8]),
        ("c", 2, [0.6363531339270710, 0.019331533279357174, 2]),
        ("ct", 0, [0.04027039699906221, 0.1, 0]),
        ("ct", "auto", [0.08767384722550585, 0.1, 2]),
    ],
)
def test_kpss_statistics(history, regression, nlags, expected):
    settings = [{"attr": key} for key in ("teststat", "pvalue", "usedlag")]
    result = history.select(ts.kpss("y", settings, regression=regression, nlags=nlags))
    np.testing.assert_allclose(result.row(0), expected, rtol=1e-12)
    if regression == "c" and nlags == "auto":
        assert history.select(ts.kpss("y")).item() == result.item(0, 0)


def test_kpss_drops_nulls_and_interpolates_trend_pvalue(history):
    result = history.select(ts.kpss(pl.col("y").diff(), regression="ct", attr="pvalue"))
    assert result.item() == pytest.approx(0.02535204867482842, rel=1e-12)


@pytest.mark.parametrize(
    "calculator, expected",
    [
        (ts.ljung_box, [12.88724757811207, 0.00488689340679006, 0.0036952407411023056]),
        (ts.box_pierce, [10.29666268545712, 0.016205635959260258, 0.016930017495017987]),
    ],
)
def test_serial_correlation_tests(history, calculator, expected):
    # Default lag is min(10, 16 // 5) = 3. The second test uses four degrees of freedom.
    params = [{"attr": "teststat"}, {"attr": "pvalue"}, {"lag": 6, "attr": "pvalue", "model_df": 2}]
    result = history.select(calculator("y", params, lag=3))
    np.testing.assert_allclose(result.row(0), expected, rtol=1e-12)
    assert history.select(calculator("y")).item() == result.item(0, 0)


def test_undefined_statistics_and_nonpositive_degrees_of_freedom(history):
    data = history.with_columns(flat=pl.lit(2))
    result = data.select(
        ts.kpss("flat"),
        ts.kpss("y", nlags=16),
        ts.ljung_box("flat"),
        ts.ljung_box("y", lag=3, model_df=3, attr="pvalue"),
        ts.box_pierce("y", lag=16),
    )
    assert np.isnan(result.row(0)).all()


@pytest.mark.parametrize(
    "calculator, setting",
    [
        (ts.kpss, {"nlags": -1}),
        (ts.kpss, {"regression": "bad"}),
        (ts.ljung_box, {"lag": 0}),
        (ts.ljung_box, {"model_df": -1}),
        (ts.box_pierce, {"attr": "usedlag"}),
        (ts.box_pierce, {"lags": 3}),
    ],
)
def test_invalid_settings(calculator, setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        calculator("y", setting)
