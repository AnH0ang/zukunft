import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import Panel, history, lag, ts, window
from zukunft.features import select_relevant


def test_lagged_calculators_in_history_and_windows():
    data = pl.DataFrame({"id": [1] * 5, "t": range(5), "y": [1, 2, 3, 2, 1]})
    panel = Panel(data, keys="id", time="t", target="y", freq="1i")
    previous = lag("y", 1)
    features = [history(ts.minimal(previous)), window(ts.sample_entropy(previous), 3)]

    result = panel.featurize(features).collect()

    assert result["y_lag1__mean"].to_list() == [2.0] * 5
    assert result["y_lag1__length"].to_list() == [4] * 5
    assert result["y_lag1__sample_entropy"].is_nan().all()


@pytest.mark.parametrize("n, expected", [(3, 3.0), (5, None), (7, None)])
def test_efficient_absolute_maxima_require_n_observations(n, expected):
    series = pl.DataFrame({"y": [-5, 2, None, 2]})
    feature = ts.mean_n_absolute_max("y", n)

    result = series.select(feature)

    assert result.item() == expected
    assert result.columns[0] in {expr.meta.output_name() for expr in ts.efficient("y")}


@pytest.fixture
def signals():
    x = np.arange(64)
    return pl.DataFrame(
        {"x": x, "b": x >= 32, "flat": np.ones_like(x), "real": 2 * x, "binary": x >= 32}
    )


@pytest.mark.parametrize("label", ["real", "binary"])
def test_fresh_excludes_only_constant_features(signals, label):
    features = ts.relevant([pl.col("x"), pl.col("b"), pl.col("flat")])

    excluded = select_relevant([features], signals, label)

    assert excluded == {"flat"}


@pytest.mark.parametrize("attr, expected", [("imag", 0.0), ("real", 6.0)])
def test_fft_parameter_set_controls_value_and_name(attr, expected):
    feature = ts.fft_coefficient("x", {"attr": attr}, coeff=0, attr="real")

    result = pl.DataFrame({"x": [1, 2, 3]}).select(feature)

    assert result.columns == [f"x__fft_coefficient__attr_{attr}__coeff_0"]
    assert result.item() == pytest.approx(expected)


@pytest.mark.parametrize(
    "calculator, params, expected",
    [
        (ts.symmetry_looking, [{"r": 0.25}, {"r": 0.1}], (True, False)),
        (ts.index_mass_quantile, [{"q": 0.5}, {"q": 0.1}], (0.8, 0.4)),
    ],
    ids=["symmetry", "mass-quantile"],
)
def test_calculators_preserve_parameter_order(calculator, params, expected):
    series = pl.DataFrame({"y": [1, 2, 3, 4, 10]})

    result = series.select(calculator("y", params))

    assert result.row(0) == expected
    assert_frame_equal(result, series.select(calculator("y", param) for param in params))


@pytest.mark.parametrize(
    "calculator, args, error",
    [
        (ts.energy_ratio_by_chunks, ("y", {"num_segments": 2, "segment_focus": 3}), "segment"),
        (ts.change_quantiles, ("y", 0.8, 0.1, False, "var"), "ql"),
        (ts.change_quantiles, ("y", 0.1, 0.8, False, "bad"), "f_agg"),
        (ts.number_peaks, ("y", 0), "positive support"),
    ],
    ids=["segment-out-of-range", "reversed-quantiles", "unknown-reduction", "zero-support"],
)
def test_invalid_calculator_arguments(calculator, args, error):
    with pytest.raises(ValueError, match=error):
        calculator(*args)


def test_invalid_false_discovery_rate():
    with pytest.raises(ValueError, match="fdr"):
        ts.relevant([ts.mean("y")], fdr=2)
