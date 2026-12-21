"""Calculator expressions and feature scopes."""

import polars as pl
import pytest

import zukunft as zk


def test_calculators_are_importable_from_public_topic_modules():
    for name in zk.ts.__all__:
        calculator = getattr(zk.ts, name)
        topic = calculator.__module__.removeprefix("zukunft.ts.")
        assert not topic.startswith("_")
        assert getattr(getattr(zk.ts, topic), name) is calculator


def test_reducers():
    x = pl.DataFrame({"y": [1, 2, 3, 2, 1]})
    values = x.select(
        zk.ts.mean("y"),
        zk.ts.abs_energy("y"),
        zk.ts.number_peaks("y", 1),
        zk.ts.autocorrelation("y", lag=1),
        zk.ts.linear_trend("y", attr="slope"),
    )
    assert values.row(0) == pytest.approx([1.8, 19, 1, 1 / 14, 0])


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


def test_comprehensive():
    features = zk.ts.comprehensive("y")
    assert len(features) == 790
    assert len({x.meta.output_name() for x in features}) == len(features)
    df = pl.DataFrame({"y": list(range(40))})
    assert df.select(features).height == 1


def test_absolute_maxima_preset_and_history_length():
    df = pl.DataFrame({"y": [-5, 2, None, 2]})
    exprs = [zk.ts.mean_n_absolute_max("y", n) for n in (3, 5, 7)]
    preset = {x.meta.output_name() for x in zk.ts.efficient("y")}
    assert df.select(exprs).row(0) == (3.0, None, None)
    assert {x.meta.output_name() for x in exprs} <= preset


def test_fresh_continuous_and_discrete_targets():
    import numpy as np

    from zukunft.features import select_relevant

    vals = np.arange(128)
    df = pl.DataFrame(
        {
            "x": vals,
            "b": vals >= 64,
            "flat": np.ones(len(vals)),
            "real": 2 * vals,
            "binary": vals >= 64,
        }
    )
    candidates = [zk.ts.relevant([pl.col("x"), pl.col("b"), pl.col("flat")])]
    for label in ("real", "binary"):
        assert select_relevant(candidates, df, label) == {"flat"}


def test_extra_reductions_and_multiple_parameter_sets():
    frame = pl.DataFrame({"x": [1, 2, 3, 1, 2, 3, 1, 2, 3]})
    same = zk.ts.query_similarity_count("x", query=[1.0, 2.0, 3.0], threshold=0.001)
    trend = zk.ts.linear_trend_timewise("x", attr="slope")
    profile = zk.ts.matrix_profile("x", m=3, feature="mean")
    assert frame.select(same, trend, profile).row(0) == pytest.approx([3, 0.1, 0])
    exprs = zk.ts.fft_coefficient("x", [{"coeff": 0, "attr": "real"}, {"coeff": 0, "attr": "imag"}])
    assert frame.select(exprs).row(0) == pytest.approx([18.0, 0.0])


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
