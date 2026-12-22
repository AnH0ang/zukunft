"""Calculator expressions and feature scopes."""

import polars as pl
import pytest

import zukunft as zk


def test_ts_scope():
    p = zk.Panel(
        pl.DataFrame({"k": [1] * 5, "t": list(range(5)), "y": [1, 2, 3, 2, 1]}),
        keys="k",
        time="t",
        target="y",
        freq="1i",
    )
    out = p.featurize(
        [
            zk.history(zk.ts.minimal(zk.lag("y", 1))),
            zk.window(zk.ts.sample_entropy(zk.lag("y", 1)), 3),
        ]
    ).collect()
    assert out["y_lag1__mean"].to_list() == [2.0] * 5


def test_absolute_maxima_preset_and_history_length():
    df = pl.DataFrame({"y": [-5, 2, None, 2]})
    exprs = [zk.ts.mean_n_absolute_max("y", n) for n in (3, 5, 7)]
    preset = {x.meta.output_name() for x in zk.ts.efficient("y")}
    assert df.select(exprs).row(0) == (3.0, None, None)
    assert {x.meta.output_name() for x in exprs} <= preset


@pytest.mark.parametrize("label", ["real", "binary"])
def test_fresh_excludes_constant_features(label):
    import numpy as np

    from zukunft.features import select_relevant

    vals = np.arange(64)
    df = pl.DataFrame(
        {
            "x": vals,
            "b": vals >= 32,
            "flat": np.ones(len(vals)),
            "real": 2 * vals,
            "binary": vals >= 32,
        }
    )
    candidates = [zk.ts.relevant([pl.col("x"), pl.col("b"), pl.col("flat")])]
    assert select_relevant(candidates, df, label) == {"flat"}


def test_single_parameter_set_overrides_defaults_in_value_and_column_name():
    expr = zk.ts.fft_coefficient("x", {"attr": "imag"}, coeff=0, attr="real")
    result = pl.DataFrame({"x": [1, 2, 3]}).select(expr)
    assert result.columns == ["x__fft_coefficient__attr_imag__coeff_0"]
    assert result.item() == pytest.approx(0.0)


def test_invalid_calculator_settings():
    with pytest.raises(ValueError, match="segment"):
        zk.ts.energy_ratio_by_chunks("y", num_segments=2, segment_focus=3)
    with pytest.raises(ValueError, match="ql"):
        zk.ts.change_quantiles("y", 0.8, 0.1, False, "var")
    with pytest.raises(ValueError, match="f_agg"):
        zk.ts.change_quantiles("y", 0.1, 0.8, False, "bad")
    with pytest.raises(ValueError, match="positive support"):
        zk.ts.number_peaks("y", 0)
    with pytest.raises(ValueError, match="fdr"):
        zk.ts.relevant([zk.ts.mean("y")], fdr=2)
