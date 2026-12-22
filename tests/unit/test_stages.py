"""Cutoff-aware preprocessing and inversion of fitted transforms."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import Forecaster, models, outliers
from zukunft import preprocessing as pp
from zukunft import transforms as tr
from zukunft.features import lag, rebase
from zukunft.panel import Panel


@pytest.fixture
def panel():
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


@pytest.fixture
def training_panel(panel):
    return panel.as_of(4)


def with_spike(panel, t):
    spike = pl.when(pl.col("t") == t).then(1000).otherwise(pl.col("y"))
    return panel.replace(frame=panel.frame.with_columns(y=spike))


def predictions(panel, h, value):
    return panel.future(h).select("k", "t", pl.lit(value).alias("pred")).collect()


def test_mask_and_impute(panel):
    gapped = panel.replace(frame=panel.frame.filter(pl.col("t") != 2)).as_of(4)
    stages = [
        pp.fill_gaps(),
        pp.impute("linear"),
        pp.mask(0, 0),
        pp.censor(when=pl.col("x") == 15),
        pp.with_columns(pl.col("x").forward_fill()),
    ]

    data = pp.preprocess(stages, gapped).frame.collect()

    assert data["y"].to_list() == [1, 2, 3, 4, 5, None, 2, 4, 6, 8, 10, None]
    assert data["x"].head(6).to_list() == [12, 13, 13, 15, 16, 17]
    assert pp.flags(stages, gapped).collect()["_zk_flag"].sum() == 3


def test_hampel_clips_spikes(panel):
    spiked = with_spike(panel, 2)
    detector = outliers.hampel(window=5, sigmas=3)

    found = outliers.detect(spiked, detector)
    fixed = pp.preprocess([pp.outliers(detector, method="clip")], spiked).frame.collect()

    assert found.filter(pl.col("is_outlier"))["t"].to_list() == [2, 2]
    assert fixed["y"].max() < 50


@pytest.mark.parametrize("method", ["robust", "robust_mad"])
def test_inverse_scaling_restores_points_and_quantiles(training_panel, method):
    stages = [tr.log1p(), tr.scale(method, by=training_panel.keys)]
    scaled, state = tr.fit_transforms(stages, training_panel)
    pred = scaled.frame.select(
        "k", "t", pl.col("y").alias("pred"), pl.col("y").alias("q0.1")
    ).collect()

    out = tr.invert_transforms(stages, pred, state, training_panel)

    expected = training_panel.frame.collect()["y"].to_list()
    assert out["pred"].to_list() == pytest.approx(expected)
    assert out["q0.1"].to_list() == pytest.approx(expected)


def test_custom_transform_centers_each_series_on_its_median(panel):
    centre = tr.custom(
        state=[pl.col("y").median().alias("med")],
        apply=pl.col("y") - pl.col("med"),
        invert=pl.col("y") + pl.col("med"),
        by=["k"],
        name="centre",
    )

    scaled, state = tr.fit_transforms([centre], panel.as_of(3))

    assert scaled.frame.collect()["y"].head(4).to_list() == [-1.5, -0.5, 0.5, 1.5]
    assert state["centre"]["med"].to_list() == [2.5, 5.0]


def test_seasonal_difference_accumulates_each_phase_separately(training_panel):
    stage = tr.diff(2)
    _, state = tr.fit_transforms([stage], training_panel)

    out = tr.invert_transforms([stage], predictions(training_panel, 4, 2.0), state, training_panel)

    assert out["pred"].to_list() == [6, 7, 8, 9, 10, 12, 12, 14]


def test_replaced_stages_are_inverted_in_reverse_order(training_panel):
    stages = [
        tr.scale(by=training_panel.keys).replace(name="level", on=["x", "y"], method="minmax"),
        tr.diff().replace(name="change", season=2),
    ]
    _, state = tr.fit_transforms(stages, training_panel)

    out = tr.invert_transforms(stages, predictions(training_panel, 2, 0.5), state, training_panel)

    assert set(state) == {"level", "change"}
    assert out["pred"].to_list() == [6, 7, 12, 14]


@pytest.mark.parametrize(
    "stage, changes, error",
    [
        pytest.param(tr.scale(), {"method": "unknown"}, "scale method", id="scale-method"),
        pytest.param(tr.scale(), {"window": 5}, "scale window", id="scale-window"),
        pytest.param(tr.diff(), {"season": 0}, "positive lag", id="diff-season"),
        pytest.param(tr.auto_diff(), {"max_diffs": 0}, "positive max_diffs", id="auto-diff-limit"),
        pytest.param(
            tr.deseasonalize(7), {"season": 0}, "positive seasonal period", id="seasonal-period"
        ),
        pytest.param(
            tr.deseasonalize(7), {"method": "unknown"}, "deseasonalize method", id="seasonal-method"
        ),
        pytest.param(pp.impute(), {"method": "unknown"}, "impute method", id="imputation-method"),
        pytest.param(pp.impute(), {"method": "constant"}, "requires value=", id="missing-constant"),
        pytest.param(pp.mask(1, 2), {"start": 3}, "start <= end", id="mask-range"),
        pytest.param(outliers.hampel(), {"window": 0}, "positive length", id="hampel-window"),
        pytest.param(
            outliers.model(None),
            {"quantiles": [0.99, 0.01]},
            "increasing quantiles",
            id="reversed-quantiles",
        ),
    ],
)
def test_stage_rejects_invalid_settings(stage, changes, error):
    with pytest.raises(ValueError, match=error):
        stage.replace(**changes)


def test_log_rejects_nonfinite_results(panel):
    negative = panel.replace(frame=panel.frame.with_columns(-pl.col("y")))
    with pytest.raises(ValueError, match="finite"):
        tr.fit_transforms([tr.log1p()], negative)


@pytest.mark.parametrize(
    "stage",
    [
        pytest.param(tr.boxcox(by="k"), id="boxcox-by-key"),
        pytest.param(tr.boxcox(0), id="boxcox-log"),
        pytest.param(tr.auto_diff(season="auto"), id="auto-diff"),
        pytest.param(tr.deseasonalize(2), id="additive"),
        pytest.param(tr.deseasonalize(2, method="multiplicative"), id="multiplicative"),
        pytest.param(tr.scale(by="s"), id="scale-by-static"),
    ],
)
def test_transform_roundtrip(panel, stage):
    tr.check_transform(stage, panel)


def test_detrend_extrapolates_each_series(panel):
    stages = [tr.detrend()]
    _, state = tr.fit_transforms(stages, panel)

    out = tr.invert_transforms(stages, predictions(panel, 2, 0.0), state, panel)

    assert out["pred"].to_list() == pytest.approx([7, 8, 14, 16])


def test_running_scale_rebases_lags_and_labels_together(panel):
    stage = tr.scale("mean_abs", window=2)
    scaled, _ = tr.fit_transforms([stage], panel)
    direct = rebase(scaled, 2)
    # Predict the value 6 from values 3 and 4, dividing the label and lag by 3.5.
    row = direct.featurize([lag("y", 1), lag("y", 3)], step=2).filter(
        (pl.col("k") == "a") & (pl.col("t") == 5)
    )
    assert row.select("y_lag1", "y_lag3").collect().row(0) == pytest.approx([4 / 3.5, 3 / 3.5])
    assert direct.frame.collect()["y"][5] == pytest.approx(6 / 3.5)


def test_running_scale_inverts_forecasts_with_the_last_window(panel):
    stages = [tr.scale("mean_abs", window=2)]
    _, state = tr.fit_transforms(stages, panel)

    result = tr.invert_transforms(stages, predictions(panel, 1, 1.0), state, panel)

    assert result["pred"].to_list() == [5.5, 11.0]


def test_running_scale_preserves_existing_columns(panel):
    stage = tr.scale("mean_abs", window=2)
    column = "_zk_mean_abs_2"
    conflict = panel.replace(frame=panel.frame.rename({"x": column}), known=column)
    with pytest.raises(pl.exceptions.DuplicateError, match=column):
        tr.fit_transforms([stage], conflict)


def test_scaling_covariates_leaves_predictions_unchanged(panel):
    stages = [tr.scale(on=["x", "s"])]
    pred = predictions(panel, 2, 4.0)

    scaled, state = tr.fit_transforms(stages, panel)

    assert scaled.frame.collect()["x"].mean() == pytest.approx(0.0)
    assert_frame_equal(tr.invert_transforms(stages, pred, state, panel), pred)


def test_scaling_excludes_flagged_rows(panel):
    masked = pp.preprocess([pp.mask(5, 5)], panel)
    _, state = tr.fit_transforms([tr.scale(by=panel.keys)], masked)
    assert state["scale"]["center"].to_list() == [3.0, 6.0]


def test_scaling_a_string_column_leaves_the_panel_unchanged(training_panel):
    fitted, _ = tr.fit_transforms([tr.scale(on="s")], training_panel)
    assert_frame_equal(fitted.frame.collect(), training_panel.frame.collect())


def test_custom_transform_protocol(panel):
    class Double:
        name = "double"

        def fit(self, panel):
            return pl.LazyFrame({"factor": [2]})

        def apply(self, frame, state):
            return frame.with_columns(pl.col("y") * state.collect().item())

        def invert(self, frame, state):
            return frame.with_columns(pl.col("pred", "q0.9") / state.collect().item())

    tr.check_transform(Double(), panel)


@pytest.mark.parametrize(
    "transform, error",
    [
        pytest.param(tr.custom([], pl.col("y") + 1, pl.col("y")), "round trip", id="lossy"),
        pytest.param(tr.custom([], -pl.col("y"), -pl.col("y")), "increasing", id="decreasing"),
        pytest.param(
            tr.custom([pl.col("y").mean()], pl.col("y"), pl.col("y")),
            "collides",
            id="name-conflict",
        ),
    ],
)
def test_rejects_invalid_custom_transforms(panel, transform, error):
    with pytest.raises(ValueError, match=error):
        tr.check_transform(transform, panel)


def test_rejects_duplicate_transform_names(panel):
    with pytest.raises(ValueError, match="Duplicate"):
        tr.fit_transforms([tr.scale(), tr.scale()], panel)


def test_scale_rejects_missing_columns(panel):
    with pytest.raises(ValueError, match="unknown column"):
        tr.fit_transforms([tr.scale(on="missing")], panel)


def test_log_smearing_corrects_only_the_mean(panel):
    stage = tr.log1p(bias="smearing")
    _, state = tr.fit_transforms([stage], panel)
    insample = panel.frame.select("k", "t", ((pl.col("y") + 1) / 2 - 1).alias("pred")).collect()
    pred = predictions(panel, 1, 0.0).with_columns(pl.lit(0.0).alias("q0.5"))

    tr.smearing(state, [stage], panel, lambda _: insample)
    out = tr.invert_transforms([stage], pred, state, panel)

    assert out["pred"].to_list() == [1.0, 1.0]
    assert out["q0.5"].to_list() == [0.0, 0.0]


@pytest.mark.parametrize(
    "method, expected",
    [("forward", 2), ("backward", 4), ("median", 4), ("mean", 3.6), ("constant", 8)],
)
def test_imputation_boundaries(panel, method, expected):
    missing = panel.replace(frame=panel.frame.with_columns(y=pl.when(pl.col("t") != 2).then("y")))

    out = pp.preprocess([pp.impute(method, value=8)], missing).frame.collect()

    assert out["y"][2] == pytest.approx(expected)


@pytest.mark.parametrize("detector", [outliers.stl(2), outliers.zscore(3)], ids=lambda d: d.kind)
def test_outlier_bounds(panel, detector):
    report = outliers.detect(panel, detector)
    assert report["pred"].is_finite().all()
    assert (report["lower"] <= report["upper"]).all()


def test_model_detector_respects_prediction_intervals(panel):
    detector = outliers.model(Forecaster({"last": models.Naive()}))

    result = outliers.detect(with_spike(panel, 5), detector)

    assert result.filter(pl.col("is_outlier"))["t"].to_list() == [5, 5]


def test_model_detector_requires_enough_history(panel):
    detector = outliers.model(Forecaster({"last": models.Naive()}))
    with pytest.raises(ValueError, match="three observations"):
        outliers.detect(panel.as_of(1), detector)


def test_model_detector_requires_a_single_model(panel):
    fc = Forecaster({"last": models.Naive(), "avg": models.HistoricAverage()})
    with pytest.raises(ValueError, match="exactly one"):
        outliers.detect(panel, outliers.model(fc))
