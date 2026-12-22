"""Cutoff-aware preprocessing and inversion of fitted transforms."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import Forecaster, models, outliers
from zukunft import preprocessing as pp
from zukunft import transforms as tr
from zukunft.features import lag, rebase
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


def with_spike(t):
    p = example()
    spike = pl.when(pl.col("t") == t).then(1000).otherwise(pl.col("y"))
    return p.replace(frame=p.frame.with_columns(y=spike))


def predictions(panel, h, value):
    return panel.future(h).select("k", "t", pl.lit(value).alias("pred")).collect()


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

    data = pp.preprocess(stages, p).frame.collect()

    assert data["y"].to_list() == [1, 2, 3, 4, 5, None, 2, 4, 6, 8, 10, None]
    assert data["x"].to_list()[:6] == [12, 13, 13, 15, 16, 17]
    assert pp.flags(stages, p).collect()["_zk_flag"].sum() == 3


def test_hampel_clips_spikes():
    panel = with_spike(2)
    detector = outliers.hampel(window=5, sigmas=3)

    found = outliers.detect(panel, detector)
    fixed = pp.preprocess([pp.outliers(detector, method="clip")], panel).frame.collect()

    assert found.filter(pl.col("is_outlier"))["t"].to_list() == [2, 2]
    assert fixed["y"].max() < 50


@pytest.mark.parametrize("method", ["robust", "robust_mad"])
def test_inverse_scaling_restores_points_and_quantiles(method):
    p = example().as_of(4)
    stages = [tr.log1p(), tr.scale(method, by=p.keys)]
    scaled, state = tr.fit_transforms(stages, p)
    pred = scaled.frame.select(
        "k", "t", pl.col("y").alias("pred"), pl.col("y").alias("q0.1")
    ).collect()

    out = tr.invert_transforms(stages, pred, state, p)

    expected = p.frame.collect()["y"].to_list()
    assert out["pred"].to_list() == pytest.approx(expected)
    assert out["q0.1"].to_list() == pytest.approx(expected)


def test_custom_transform_centers_each_series_on_its_median():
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
    assert state["centre"]["med"].to_list() == [2.5, 5.0]


def test_seasonal_difference_accumulates_each_phase_separately():
    p = example().as_of(4)
    stage = tr.diff(2)
    _, state = tr.fit_transforms([stage], p)

    out = tr.invert_transforms([stage], predictions(p, 4, 2.0), state, p)

    assert out["pred"].to_list() == [6, 7, 8, 9, 10, 12, 12, 14]


def test_replaced_stages_are_inverted_in_reverse_order():
    p = example().as_of(4)
    stages = [
        tr.scale(by=p.keys).replace(name="level", on=["x", "y"], method="minmax"),
        tr.diff().replace(name="change", season=2),
    ]
    _, state = tr.fit_transforms(stages, p)

    out = tr.invert_transforms(stages, predictions(p, 2, 0.5), state, p)

    assert set(state) == {"level", "change"}
    assert out["pred"].to_list() == [6, 7, 12, 14]


@pytest.mark.parametrize(
    "stage,changes",
    [
        (tr.scale(), {"method": "unknown"}),
        (tr.scale(), {"window": 5}),
        (tr.diff(), {"season": 0}),
        (tr.auto_diff(), {"max_diffs": 0}),
        (tr.deseasonalize(7), {"season": 0}),
        (tr.deseasonalize(7), {"method": "unknown"}),
        (pp.impute(), {"method": "unknown"}),
        (pp.impute(), {"method": "constant"}),
        (pp.mask(1, 2), {"start": 3}),
        (outliers.hampel(), {"window": 0}),
        (outliers.model(None), {"quantiles": [0.99, 0.01]}),
    ],
)
def test_stage_rejects_invalid_settings(stage, changes):
    with pytest.raises(ValueError):
        stage.replace(**changes)


def test_log_rejects_nonfinite_results():
    panel = example()
    negative = panel.replace(frame=panel.frame.with_columns(-pl.col("y")))
    with pytest.raises(ValueError, match="finite"):
        tr.fit_transforms([tr.log1p()], negative)


@pytest.mark.parametrize(
    "stage",
    [
        tr.boxcox(by="k"),
        tr.boxcox(0),
        tr.auto_diff(season="auto"),
        tr.deseasonalize(2),
        tr.deseasonalize(2, method="multiplicative"),
        tr.scale(by="s"),
    ],
)
def test_transform_roundtrip(stage):
    tr.check_transform(stage, example())


def test_detrend_extrapolates_each_series():
    p = example()
    stages = [tr.detrend()]
    _, state = tr.fit_transforms(stages, p)

    out = tr.invert_transforms(stages, predictions(p, 2, 0.0), state, p)

    assert out["pred"].to_list() == pytest.approx([7, 8, 14, 16])


def test_running_scale_rebases_lags_and_labels_together():
    p = example()
    stage = tr.scale("mean_abs", window=2)
    scaled, _ = tr.fit_transforms([stage], p)
    direct = rebase(scaled, 2)
    # Predict the value 6 from values 3 and 4, dividing the label and lag by 3.5.
    row = direct.featurize([lag("y", 1), lag("y", 3)], step=2).filter(
        (pl.col("k") == "a") & (pl.col("t") == 5)
    )
    assert row.select("y_lag1", "y_lag3").collect().row(0) == pytest.approx([4 / 3.5, 3 / 3.5])
    assert direct.frame.collect()["y"][5] == pytest.approx(6 / 3.5)


def test_running_scale_inverts_forecasts_with_the_last_window():
    p = example()
    stages = [tr.scale("mean_abs", window=2)]
    _, state = tr.fit_transforms(stages, p)

    result = tr.invert_transforms(stages, predictions(p, 1, 1.0), state, p)

    assert result["pred"].to_list() == [5.5, 11.0]


def test_running_scale_preserves_existing_columns():
    p = example()
    stage = tr.scale("mean_abs", window=2)
    column = "_zk_mean_abs_2"
    conflict = p.replace(frame=p.frame.rename({"x": column}), known=column)
    with pytest.raises(pl.exceptions.DuplicateError, match=column):
        tr.fit_transforms([stage], conflict)


def test_scaling_covariates_leaves_predictions_unchanged():
    p = example()
    stages = [tr.scale(on=["x", "s"])]
    pred = predictions(p, 2, 4.0)

    scaled, state = tr.fit_transforms(stages, p)

    assert scaled.frame.collect()["x"].mean() == pytest.approx(0.0)
    assert_frame_equal(tr.invert_transforms(stages, pred, state, p), pred)


def test_scaling_excludes_flagged_rows():
    p = pp.preprocess([pp.mask(5, 5)], example())
    _, state = tr.fit_transforms([tr.scale(by=p.keys)], p)
    assert state["scale"]["center"].to_list() == [3.0, 6.0]


def test_scaling_a_string_column_leaves_the_panel_unchanged():
    p = example().as_of(4)
    fitted, _ = tr.fit_transforms([tr.scale(on="s")], p)
    assert_frame_equal(fitted.frame.collect(), p.frame.collect())


def test_custom_transform_protocol():
    class Double:
        name = "double"

        def fit(self, panel):
            return pl.LazyFrame({"factor": [2]})

        def apply(self, frame, state):
            return frame.with_columns(pl.col("y") * state.collect().item())

        def invert(self, frame, state):
            return frame.with_columns(pl.col("pred", "q0.9") / state.collect().item())

    tr.check_transform(Double(), example())


@pytest.mark.parametrize(
    "transform,error",
    [
        (tr.custom([], pl.col("y") + 1, pl.col("y")), "round trip"),
        (tr.custom([], -pl.col("y"), -pl.col("y")), "increasing"),
        (tr.custom([pl.col("y").mean()], pl.col("y"), pl.col("y")), "collides"),
    ],
)
def test_rejects_invalid_custom_transforms(transform, error):
    with pytest.raises(ValueError, match=error):
        tr.check_transform(transform, example())


def test_rejects_duplicate_transform_names():
    with pytest.raises(ValueError, match="Duplicate"):
        tr.fit_transforms([tr.scale(), tr.scale()], example())


def test_scale_rejects_missing_columns():
    with pytest.raises(ValueError, match="unknown column"):
        tr.fit_transforms([tr.scale(on="missing")], example())


def test_log_smearing_corrects_only_the_mean():
    p = example()
    stage = tr.log1p(bias="smearing")
    _, state = tr.fit_transforms([stage], p)
    insample = p.frame.select("k", "t", ((pl.col("y") + 1) / 2 - 1).alias("pred")).collect()
    tr.smearing(state, [stage], p, lambda panel: insample)
    pred = predictions(p, 1, 0.0).with_columns(pl.lit(0.0).alias("q0.5"))
    out = tr.invert_transforms([stage], pred, state, p)
    assert out["pred"].to_list() == [1.0, 1.0]
    assert out["q0.5"].to_list() == [0.0, 0.0]


@pytest.mark.parametrize(
    "method,expected",
    [("forward", 2), ("backward", 4), ("median", 4), ("mean", 3.6), ("constant", 8)],
)
def test_imputation_boundaries(method, expected):
    p = example()
    p = p.replace(
        frame=p.frame.with_columns(pl.when(pl.col("t") != 2).then(pl.col("y")).alias("y"))
    )
    out = pp.preprocess([pp.impute(method, value=8)], p).frame.collect()
    assert out["y"][2] == pytest.approx(expected)


@pytest.mark.parametrize("detector", [outliers.stl(2), outliers.zscore(3)])
def test_outlier_bounds(detector):
    report = outliers.detect(example(), detector)
    assert report["pred"].is_finite().all()
    assert (report["lower"] <= report["upper"]).all()


def test_model_detector_respects_prediction_intervals():
    detector = outliers.model(Forecaster({"last": models.Naive()}))

    result = outliers.detect(with_spike(5), detector)

    assert result.filter(pl.col("is_outlier"))["t"].to_list() == [5, 5]


def test_model_detector_requires_enough_history():
    detector = outliers.model(Forecaster({"last": models.Naive()}))
    with pytest.raises(ValueError, match="three observations"):
        outliers.detect(example().as_of(1), detector)


def test_model_detector_requires_a_single_model():
    fc = Forecaster({"last": models.Naive(), "avg": models.HistoricAverage()})
    with pytest.raises(ValueError, match="exactly one"):
        outliers.detect(example(), outliers.model(fc))
