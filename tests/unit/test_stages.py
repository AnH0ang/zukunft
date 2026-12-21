"""Cutoff-aware preprocessing and inversion of fitted transforms."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import outliers
from zukunft import preprocessing as pp
from zukunft.panel import Panel


def example():
    return Panel(
        pl.DataFrame(
            {
                "k": ["a"] * 6 + ["b"] * 6,
                "t": list(range(6)) * 2,
                "y": [1, 2, 3, 4, 5, 6, 2, 4, 6, 8, 10, 12],
                "x": range(12, 24),
                "s": ["A"] * 6 + ["B"] * 6,
            }
        ).reverse(),
        keys="k",
        time="t",
        freq="1i",
        target="y",
        known="x",
        static="s",
    )


def test_mask_and_impute():
    p = example()
    p = p.replace(frame=p.frame.filter(pl.col("t") != 2)).as_of(4)
    stages = [
        pp.fill_gaps(),
        pp.impute("linear"),
        pp.mask(0, 0),
        pp.censor(when=pl.col("x") == 15),
        pp.with_columns(pl.col("x").forward_fill()),
    ]
    hist = pp.preprocess(stages, p)
    assert hist.validate()["gaps"].sum() == 0
    data = hist.frame.collect()
    assert data["y"].to_list() == [1, 2, 3, 4, 5, None, 2, 4, 6, 8, 10, None]
    assert data["x"].to_list()[:6] == [12, 13, 13, 15, 16, 17]
    assert data["_zk_flag"].sum() == 3
    assert pp.flags(stages, p).collect()["_zk_flag"].sum() == 3


def test_outlier():
    p = example()
    p = p.replace(
        frame=p.frame.with_columns(
            pl.when(pl.col("t") == 2).then(100).otherwise(pl.col("y")).alias("y")
        )
    )
    detector = outliers.hampel(window=5, sigmas=3)
    found = outliers.detect(p, detector)
    assert found.filter(pl.col("is_outlier"))["t"].to_list() == [2, 2]
    fixed = pp.preprocess([pp.outliers(detector, method="clip")], p).frame.collect()
    assert fixed["y"].max() < 50


@pytest.mark.parametrize("method", ["standard", "minmax", "robust", "robust_mad", "mean_abs"])
def test_scales(method):
    from zukunft import transforms as tr

    p = example().as_of(4)
    stages = [tr.log1p(), tr.scale(method, by=p.keys)]
    scaled, state = tr.fit_transforms(stages, p)
    assert state["scale"].height == 2
    assert_frame_equal(
        scaled.frame.collect(), tr.apply_transforms(stages, p, state).frame.collect()
    )
    pred = scaled.frame.select(
        "k", "t", pl.col("y").alias("pred"), pl.col("y").alias("q0.1")
    ).collect()
    out = tr.invert_transforms(stages, pred, state, p)
    assert out["pred"].to_list() == pytest.approx(p.frame.collect()["y"].to_list())
    assert out["q0.1"].to_list() == pytest.approx(p.frame.collect()["y"].to_list())


def test_custom():
    from zukunft import transforms as tr

    centre = tr.custom(
        state=[pl.col("y").median().alias("med")],
        apply=pl.col("y") - pl.col("med"),
        invert=pl.col("y") + pl.col("med"),
        by=["k"],
        name="centre",
    )
    p = example().as_of(3)
    scaled, state = tr.fit_transforms([centre], p)
    assert scaled.frame.collect()["y"].to_list()[:4] == [-1.5, -0.5, 0.5, 1.5]
    assert state["centre"].sort("k")["med"].to_list() == [2.5, 5.0]
    tr.check_transform(centre, p)


def test_diff():
    from zukunft import transforms as tr

    p = example().as_of(4)
    stage = tr.diff(2)
    scaled, state = tr.fit_transforms([stage], p)
    assert scaled.frame.collect()["y"].to_list()[:6] == [None, None, 2, 2, 2, None]
    pred = p.future(4).select("k", "t", pl.lit(2.0).alias("pred")).collect()
    out = tr.invert_transforms([stage], pred, state, p)
    assert out["pred"].to_list() == [6, 7, 8, 9, 10, 12, 12, 14]


def test_replaced_stages_keep_their_behavior_and_independent_state():
    from zukunft import transforms as tr

    p = example().as_of(4)
    original = tr.scale(by=p.keys)
    scaled = original.replace(name="level", on=["x", "y"], method="minmax")
    delta = tr.diff().replace(name="change", season=2)
    stages = [scaled, delta]
    fitted, state = tr.fit_transforms(stages, p)
    assert set(state) == {"level", "change"}
    assert state["level"]["y_scale"].to_list() == [4.0, 8.0]
    assert state["change"]["period"].to_list() == [2, 2]
    assert_frame_equal(
        fitted.frame.collect(), tr.apply_transforms(stages, p, state).frame.collect()
    )

    # Undo the lag on the scaled history before restoring the original units.
    pred = p.future(2).select("k", "t", pl.lit(0.5).alias("pred")).collect()
    assert tr.invert_transforms(stages, pred, state, p)["pred"].to_list() == [6, 7, 12, 14]
    assert original.fit(p).collect()["center"].to_list() == [3.0, 6.0]


def test_replacing_a_group_or_sequence_normalizes_the_new_value():
    from zukunft import transforms as tr

    original = tr.scale(by="store")
    assert original.replace(by="region").by == ("region",)
    assert original.by == ("store",)
    levels = [0.1, 0.9]
    detector = outliers.model(None).replace(quantiles=levels)
    levels.clear()
    assert detector.quantiles == (0.1, 0.9)


def test_replaced_stage_settings_are_validated():
    from zukunft import transforms as tr

    with pytest.raises(ValueError, match="positive lag"):
        tr.diff().replace(season=0)
    with pytest.raises(ValueError, match="constant"):
        pp.impute().replace(method="constant")
    with pytest.raises(ValueError, match="start"):
        pp.mask(1, 2).replace(start=3)
    with pytest.raises(ValueError, match="positive"):
        outliers.hampel().replace(window=0)
    with pytest.raises(ValueError, match="method"):
        pp.outliers(outliers.zscore()).replace(method="unknown")


def test_finite():
    from zukunft import transforms as tr

    p = example()
    with pytest.raises(ValueError, match="finite"):
        tr.fit_transforms([tr.log1p()], p.replace(frame=p.frame.with_columns(-pl.col("y"))))


def test_native_transform_roundtrips_and_extrapolation():
    import zukunft as zk
    from zukunft import transforms as tr

    p = example()
    for stage in (
        tr.boxcox(by=p.keys),
        tr.boxcox(0),
        tr.boxcox(0.5),
        tr.auto_diff(),
        tr.auto_diff(season="auto"),
        tr.detrend(),
        tr.deseasonalize(2),
        tr.deseasonalize(2, method="multiplicative"),
        tr.scale(by="s"),
        tr.scale("mean_abs", window=3),
    ):
        zk.testing.check_transform(stage, p)
    trend = tr.detrend()
    residuals, states = tr.fit_transforms([trend], p)
    assert residuals.frame.collect()["y"].to_list() == pytest.approx([0] * 12)
    zero = p.future(2).select("k", "t", pl.lit(0.0).alias("pred")).collect()
    assert tr.invert_transforms([trend], zero, states, p)["pred"].to_list() == pytest.approx(
        [7, 8, 14, 16]
    )


def test_running_scale_rebases_lags_and_labels_together():
    from zukunft import transforms as tr
    from zukunft.features import lag, rebase

    p = example()
    stage = tr.scale("mean_abs", window=2)
    scaled, state = tr.fit_transforms([stage], p)
    direct = rebase(scaled, 2)
    # Predict the value 6 from values 3 and 4, dividing the label and lag by 3.5.
    row = direct.featurize([lag("y", 1), lag("y", 3)], step=2).filter(
        (pl.col("k") == "a") & (pl.col("t") == 5)
    )
    assert row.select("y_lag1", "y_lag3").collect().row(0) == pytest.approx([4 / 3.5, 3 / 3.5])
    assert direct.frame.collect()["y"][5] == pytest.approx(6 / 3.5)
    pred = p.future(1).select("k", "t", pl.lit(1.0).alias("pred")).collect()
    assert tr.invert_transforms([stage], pred, state, p)["pred"].to_list() == [5.5, 11.0]


def test_running_scale_preserves_existing_columns():
    from zukunft import transforms as tr

    p = example()
    stage = tr.scale("mean_abs", window=2)
    column = "_zk_mean_abs_2"
    conflict = p.replace(frame=p.frame.rename({"x": column}), known=column)
    with pytest.raises(pl.exceptions.DuplicateError, match=column):
        tr.fit_transforms([stage], conflict)
    with pytest.raises(pl.exceptions.DuplicateError, match=column):
        tr.fit_transforms([stage, stage.replace(name="second")], p)


def test_nontarget_scaling_and_flagged_rows():
    from zukunft import transforms as tr

    p = pp.preprocess([pp.mask(5, 5)], example())
    stage = tr.scale(on=["x", "s"])
    scaled, state = tr.fit_transforms([stage], p)
    assert scaled.frame.collect()["x"].mean() == pytest.approx(0.0)
    assert scaled.frame.collect()["s"].to_list() == ["A"] * 6 + ["B"] * 6
    pred = p.future(2).select("k", "t", pl.lit(4.0).alias("pred")).collect()
    assert_frame_equal(tr.invert_transforms([stage], pred, state, p), pred)
    _, stats = tr.fit_transforms([tr.scale(by=p.keys)], p)
    assert stats["scale"]["center"].to_list() == [3.0, 6.0]
    noop = [tr.scale(on="s")]
    fitted, _ = tr.fit_transforms(noop, p)
    assert_frame_equal(fitted.frame.collect(), p.frame.collect())
    assert_frame_equal(tr.plan_transforms(noop, p).frame.collect(), p.frame.collect())


def test_custom_transform_protocol_and_diagnostics():
    from zukunft import transforms as tr

    class Center:
        name = "center"

        def fit(self, panel):
            return panel.frame.select(pl.col(panel.target).mean().alias("mean"))

        def apply(self, frame, state):
            return (
                frame.join(state, how="cross")
                .with_columns(pl.col("y") - pl.col("mean"))
                .drop("mean")
            )

        def invert(self, frame, state):
            return (
                frame.join(state, how="cross")
                .with_columns(pl.col("pred", "q0.9") + pl.col("mean"))
                .drop("mean")
            )

    p = example().as_of(4)
    tr.check_transform(Center(), p)
    stages = [tr.log1p(), Center()]
    fitted, state = tr.fit_transforms(stages, p)
    planned = tr.plan_transforms(stages, p)
    assert_frame_equal(
        planned.frame.sort("k", "t").collect(), fitted.frame.sort("k", "t").collect()
    )
    later = example().as_of(5)
    updated = tr.apply_transforms(stages, later, state)
    expected = later.frame.with_columns(pl.col("y").log1p() - state["center"].item())
    assert_frame_equal(updated.frame.sort("k", "t").collect(), expected.sort("k", "t").collect())
    with pytest.raises(ValueError, match="round trip"):
        tr.check_transform(tr.custom([], pl.col("y") + 1, pl.col("y")), example())
    with pytest.raises(ValueError, match="increasing"):
        tr.check_transform(tr.custom([], -pl.col("y"), -pl.col("y")), example())
    with pytest.raises(ValueError, match="collides"):
        tr.fit_transforms([tr.custom([pl.col("y").mean()], pl.col("y"), pl.col("y"))], example())
    with pytest.raises(ValueError, match="Duplicate"):
        tr.fit_transforms([tr.scale(), tr.scale()], example())
    for col in ("missing", "k", "t"):
        with pytest.raises(ValueError, match="scale"):
            tr.fit_transforms([tr.scale(on=col)], example())
    with pytest.raises(ValueError, match="by="):
        tr.fit_transforms([tr.scale(by="x")], example())


def test_log_smearing_corrects_only_the_mean():
    from zukunft import transforms as tr

    p = example()
    stage = tr.log1p(bias="smearing")
    _, state = tr.fit_transforms([stage], p)
    insample = p.frame.select("k", "t", ((pl.col("y") + 1) / 2 - 1).alias("pred")).collect()
    tr.smearing(state, [stage], p, lambda panel: insample)
    pred = (
        p.future(1).select("k", "t", pl.lit(0.0).alias("pred"), pl.lit(0.0).alias("q0.5")).collect()
    )
    out = tr.invert_transforms([stage], pred, state, p)
    assert out["pred"].to_list() == [1.0, 1.0]
    assert out["q0.5"].to_list() == [0.0, 0.0]


def test_invalid_stage_settings():
    from zukunft import transforms as tr

    for factory in (
        lambda: tr.log1p(bias="unknown"),
        lambda: tr.scale("unknown"),
        lambda: tr.diff(0),
        lambda: tr.auto_diff(0),
        lambda: tr.deseasonalize(0),
        lambda: tr.deseasonalize(7, method="unknown"),
        lambda: tr.scale("standard", window=5),
        lambda: pp.impute("unknown"),
        lambda: pp.impute("constant"),
        lambda: pp.mask(2, 1),
        lambda: pp.outliers(outliers.hampel(), method="unknown"),
        lambda: outliers.hampel(0),
        lambda: outliers.model(None, quantiles=[0.99, 0.01]),
    ):
        with pytest.raises(ValueError):
            factory()


@pytest.mark.parametrize(
    "method,expected",
    [("forward", 2), ("backward", 4), ("median", 4), ("mean", 3.6), ("constant", 8), ("zero", 0)],
)
def test_imputation_boundaries(method, expected):
    p = example()
    p = p.replace(
        frame=p.frame.with_columns(pl.when(pl.col("t") != 2).then(pl.col("y")).alias("y"))
    )
    out = pp.preprocess([pp.impute(method, value=8)], p).frame.collect()
    assert out["y"][2] == pytest.approx(expected)


def test_seasonal_and_zscore_detectors():
    p = example()
    for detector in (outliers.stl(2), outliers.zscore(3)):
        report = outliers.detect(p, detector)
        assert report.columns == [
            "k",
            "t",
            "actual",
            "pred",
            "lower",
            "upper",
            "score",
            "is_outlier",
        ]
        assert report.height == 12
        assert report["pred"].is_finite().all()
        assert (report["lower"] <= report["upper"]).all()


def test_model_detector_respects_prediction_intervals():
    import zukunft as zk

    p = example()
    p = p.replace(
        frame=p.frame.with_columns(
            pl.when(pl.col("t") == 5).then(1000).otherwise(pl.col("y")).alias("y")
        )
    )
    fc = zk.Forecaster({"last": zk.models.Naive()})
    result = outliers.detect(p, outliers.model(fc))
    assert result.filter(pl.col("is_outlier"))["t"].to_list() == [5, 5]
    with pytest.raises(ValueError, match="three observations"):
        outliers.detect(p.as_of(1), outliers.model(fc))
    with pytest.raises(ValueError, match="exactly one"):
        outliers.detect(
            p,
            outliers.model(
                zk.Forecaster({"last": zk.models.Naive(), "avg": zk.models.HistoricAverage()})
            ),
        )
