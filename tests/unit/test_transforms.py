import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import preprocessing as pp
from zukunft import transforms as tr
from zukunft.features import lag, rebase


class Double:
    name = "double"

    def fit(self, panel):
        return pl.LazyFrame({"factor": [2]})

    def apply(self, frame, state):
        return frame.with_columns(pl.col("y") * state.collect().item())

    def invert(self, frame, state):
        return frame.with_columns(pl.col("pred", "q0.9") / state.collect().item())


@pytest.fixture(
    params=[
        pytest.param(tr.boxcox(by="id"), id="boxcox-by-series"),
        pytest.param(tr.boxcox(0), id="boxcox-log"),
        pytest.param(tr.auto_diff(season="auto"), id="auto-diff"),
        pytest.param(tr.deseasonalize(2), id="additive"),
        pytest.param(tr.deseasonalize(2, method="multiplicative"), id="multiplicative"),
        pytest.param(tr.scale(by="group"), id="scale-by-group"),
        pytest.param(Double(), id="custom-protocol"),
    ]
)
def transform(request):
    return request.param


def _forecast(panel, h, value):
    return panel.future(h).select("id", "t", pred=pl.lit(value)).collect()


def test_transform_round_trip(linear_panel, transform):
    tr.check_transform(transform, linear_panel)


@pytest.mark.parametrize("method", ["robust", "robust_mad"])
def test_log_and_scale_restore_points_and_quantiles(linear_panel, method):
    panel = linear_panel.as_of(4)
    stages = [tr.log1p(), tr.scale(method, by=panel.keys)]
    scaled, state = tr.fit_transforms(stages, panel)
    predictions = scaled.frame.select(
        "id", "t", pl.col("y").alias("pred"), pl.col("y").alias("q0.1")
    ).collect()

    result = tr.invert_transforms(stages, predictions, state, panel)

    expected = panel.frame.collect()["y"].to_list()
    assert result["pred"].to_list() == pytest.approx(expected)
    assert result["q0.1"].to_list() == pytest.approx(expected)


def test_robust_scale_keeps_column_order_and_flags_missing_or_constant_groups(linear_panel):
    panel = linear_panel.as_of(4)
    p = panel.replace(
        frame=panel.frame.with_columns(
            x=pl.when(pl.col("id") == "a").then(pl.lit(7)),
        )
    )
    stage = tr.scale("robust_mad", by="id", on=["x", "y"])

    _, state = tr.fit_transforms([stage], p)

    expected = pl.DataFrame(
        {
            "id": ["a", "b"],
            "x_center": [7.0, None],
            "x_scale": [1.0, 1.0],
            "x_zero_variance": [True, True],
            "y_center": [3.0, 6.0],
            "y_scale": [1.0, 2.0],
            "y_zero_variance": [False, False],
        }
    )
    assert_frame_equal(state["scale"], expected)


def test_custom_transform_centers_each_series_on_its_median(linear_panel):
    center = tr.custom(
        state=[pl.col("y").median().alias("median")],
        apply=pl.col("y") - pl.col("median"),
        invert=pl.col("y") + pl.col("median"),
        by=["id"],
        name="center",
    )

    scaled, state = tr.fit_transforms([center], linear_panel.as_of(3))

    assert state["center"]["median"].to_list() == [2.5, 5.0]
    assert scaled.frame.filter(pl.col("t") <= 3).collect()["y"].to_list() == [
        -1.5,
        -0.5,
        0.5,
        1.5,
        -3,
        -1,
        1,
        3,
    ]


@pytest.mark.parametrize(
    "stage, h, value, expected",
    [
        pytest.param(tr.detrend(), 2, 0.0, [7, 8, 14, 16], id="extrapolate-trend"),
        pytest.param(tr.scale("mean_abs", window=2), 1, 1.0, [5.5, 11.0], id="last-window-scale"),
    ],
)
def test_inverse_forecast(linear_panel, stage, h, value, expected):
    _, state = tr.fit_transforms([stage], linear_panel)
    forecast = _forecast(linear_panel, h, value)

    result = tr.invert_transforms([stage], forecast, state, linear_panel)

    assert result["pred"].to_list() == pytest.approx(expected)


def test_inverse_difference_accumulates_each_seasonal_phase(linear_panel):
    panel = linear_panel.as_of(4)
    stages = [tr.diff(2)]
    _, state = tr.fit_transforms(stages, panel)

    result = tr.invert_transforms(stages, _forecast(panel, 4, 2.0), state, panel)

    assert result["pred"].to_list() == [6, 7, 8, 9, 10, 12, 12, 14]


def test_difference_inverse_aligns_short_cycles_and_mixed_rows(linear_panel):
    panel = linear_panel.as_of(4)
    # Series b ends early with just two observations, so phase one has no anchor.
    p = panel.replace(frame=panel.frame.filter((pl.col("id") == "a") | (pl.col("t") < 2)).reverse())
    stages = [tr.diff(3)]
    _, state = tr.fit_transforms(stages, p)
    pred = pl.DataFrame(
        {
            "id": ["a", "b", "b", "a", "a", "b", "b", "a"],
            "t": [8, 9, 5, 3, 5, 7, 6, 4],
            "pred": [1.0] * 8,
            "q0.9": [2.0] * 8,
        }
    )

    out = tr.invert_transforms(stages, pred, state, p)

    assert out["pred"].to_list() == [5, 4, None, 2, 4, 5, 3, 3]
    assert out["q0.9"].to_list() == [7, 6, None, 3, 5, 6, 4, 4]


def test_difference_inverse_uses_updated_history_including_trailing_nulls(linear_panel):
    stages = [tr.diff(2)]
    _, state = tr.fit_transforms(stages, linear_panel.as_of(3))
    changed = linear_panel.frame.with_columns(
        y=pl.when((pl.col("id") != "b") | (pl.col("t") != 5)).then(pl.col("y") * 10)
    )
    updated = linear_panel.replace(frame=changed).as_of(5)

    result = tr.invert_transforms(stages, _forecast(updated, 4, 1.0), state, updated)

    assert result["pred"].to_list() == [51, 61, 52, 62, 101, None, 102, None]


def test_difference_inverse_keeps_flagged_anchors_on_the_intermediate_scale(linear_panel):
    panel = pp.preprocess([pp.mask(4, 4)], linear_panel.as_of(4))
    stages = [tr.log1p(), tr.diff()]
    _, state = tr.fit_transforms(stages, panel)

    result = tr.invert_transforms(stages, _forecast(panel, 2, 0.0), state, panel)

    assert state["diff"]["last"].to_list() == [[None], [None]]
    assert result["pred"].to_list() == pytest.approx([5, 5, 10, 10])


def test_auto_difference_restores_higher_orders_per_sample_and_series(linear_panel):
    panel = linear_panel.as_of(4)
    stages = [tr.auto_diff(season="auto", max_diffs=2)]
    # Specify the stationarity test's result to exercise different periods and orders.
    state = {"auto_diff": pl.DataFrame({"id": ["a", "b"], "period": [2, 1], "order": [2, 0]})}
    pred = pl.concat(
        _forecast(panel, 4, value).with_columns(sample=pl.lit(sample))
        for sample, value in enumerate([1.0, 2.0])
    )

    scaled = tr.apply_transforms(stages, panel, state)
    result = tr.invert_transforms(stages, pred.reverse(), state, panel).reverse()

    assert scaled.frame.filter(t=4).select("y").collect()["y"].to_list() == [0, 10]
    assert result.filter(id="a")["pred"].to_list() == [7, 8, 11, 12, 8, 9, 14, 15]
    assert result.filter(id="b")["pred"].to_list() == [1, 1, 1, 1, 2, 2, 2, 2]


def test_replaced_stages_are_inverted_in_reverse_order(linear_panel):
    panel = linear_panel.as_of(4)
    stages = [
        tr.scale(by=panel.keys).replace(name="level", on=["x", "y"], method="minmax"),
        tr.diff().replace(name="change", season=2),
    ]
    _, state = tr.fit_transforms(stages, panel)

    result = tr.invert_transforms(stages, _forecast(panel, 2, 0.5), state, panel)

    assert set(state) == {"level", "change"}
    assert result["pred"].to_list() == [6, 7, 12, 14]


def test_running_scale_future_inverse_uses_only_fitted_state(linear_panel):
    panel = linear_panel.as_of(4)
    stages = [tr.scale("mean_abs", window=2)]
    _, state = tr.fit_transforms(stages, panel)
    pred = _forecast(panel, 2, 1.0).with_columns(pl.lit(2.0).alias("q0.9"))

    def reject_scan(frame):
        pytest.fail("Forecast inversion reread the training history")

    p = panel.replace(frame=panel.frame.map_batches(reject_scan))
    result = tr.invert_transforms(stages, pred, state, p)

    assert result["pred"].to_list() == [4.5, 4.5, 9.0, 9.0]
    assert result["q0.9"].to_list() == [9.0, 9.0, 18.0, 18.0]


def test_running_scale_mixed_inverse_preserves_historical_divisors(linear_panel):
    panel = linear_panel.as_of(4)
    stages = [tr.scale("mean_abs", window=2)]
    _, state = tr.fit_transforms(stages, panel)
    pred = pl.DataFrame({"id": ["a", "a", "b"], "t": [5, 4, 0], "pred": [1.0] * 3})

    result = tr.invert_transforms(stages, pred, state, panel)

    assert result["pred"].to_list() == [4.5, 3.5, 1.0]


def test_running_scale_checks_times_after_custom_inversion(linear_panel):
    class ShiftTime(Double):
        def invert(self, frame, state):
            return frame.with_columns(pl.col("t") - 1, pl.col("pred") / 2)

    panel = linear_panel.as_of(4)
    stages = [tr.scale("mean_abs", window=2), ShiftTime()]
    _, state = tr.fit_transforms(stages, panel)

    result = tr.invert_transforms(stages, _forecast(panel, 2, 2.0), state, panel)

    assert result["pred"].to_list() == [3.5, 4.5, 7.0, 9.0]


def test_running_scale_rebases_lags_and_labels_together(linear_panel):
    scaled, _ = tr.fit_transforms([tr.scale("mean_abs", window=2)], linear_panel)

    direct = rebase(scaled, 2)
    features = direct.featurize([lag("y", 1), lag("y", 3)], step=2)

    # At t=5 the two-step forecast origin sees only values through t=3.
    scale = (3 + 4) / 2
    lags = features.filter(id="a", t=5).select("y_lag1", "y_lag3").collect()
    assert lags.row(0) == pytest.approx((4 / scale, 3 / scale))
    assert direct.frame.filter(id="a", t=5).select("y").collect().item() == pytest.approx(6 / scale)


def test_running_scale_rejects_column_collision(linear_panel):
    column = "_zk_mean_abs_2"
    panel = linear_panel.replace(frame=linear_panel.frame.rename({"x": column}), known=column)

    with pytest.raises(pl.exceptions.DuplicateError, match=column):
        tr.fit_transforms([tr.scale("mean_abs", window=2)], panel)


def test_scaling_only_covariates_leaves_forecasts_unchanged(linear_panel):
    stages = [tr.scale(on=["x", "group"])]
    forecast = _forecast(linear_panel, 2, 4.0)

    scaled, state = tr.fit_transforms(stages, linear_panel)
    result = tr.invert_transforms(stages, forecast, state, linear_panel)

    assert scaled.frame.collect()["x"].mean() == pytest.approx(0.0)
    assert_frame_equal(result, forecast)


def test_scaling_excludes_flagged_values(linear_panel):
    panel = pp.preprocess([pp.mask(5, 5)], linear_panel)

    _, state = tr.fit_transforms([tr.scale(by=panel.keys)], panel)

    assert state["scale"]["center"].to_list() == [3.0, 6.0]


def test_scaling_skips_string_columns(linear_panel):
    panel = linear_panel.as_of(4)

    scaled, _ = tr.fit_transforms([tr.scale(on="group")], panel)

    assert_frame_equal(scaled.frame.collect(), panel.frame.collect())


def test_log_smearing_corrects_the_mean_only(linear_panel):
    stages = [tr.log1p(bias="smearing")]
    _, state = tr.fit_transforms(stages, linear_panel)
    fitted = linear_panel.frame.select("id", "t", pred=(pl.col("y") + 1) / 2 - 1).collect()
    forecast = _forecast(linear_panel, 1, 0.0).with_columns(pl.lit(0.0).alias("q0.5"))

    tr.smearing(state, stages, linear_panel, lambda panel: fitted)
    result = tr.invert_transforms(stages, forecast, state, linear_panel)

    assert result.select("pred", "q0.5").rows() == [(1.0, 0.0), (1.0, 0.0)]


@pytest.mark.parametrize(
    "stage, changes, error",
    [
        (tr.scale(), {"method": "unknown"}, "scale method"),
        (tr.scale(), {"window": 5}, "mean_abs"),
        (tr.diff(), {"season": 0}, "positive lag"),
        (tr.auto_diff(), {"max_diffs": 0}, "positive max_diffs"),
        (tr.deseasonalize(7), {"season": 0}, "positive seasonal period"),
        (tr.deseasonalize(7), {"method": "unknown"}, "additive or multiplicative"),
    ],
    ids=["scaling", "window", "lag", "max-diffs", "period", "seasonal-method"],
)
def test_invalid_transform_settings(stage, changes, error):
    with pytest.raises(ValueError, match=error):
        stage.replace(**changes)


@pytest.mark.parametrize(
    "invalid, error",
    [
        (tr.custom([], pl.col("y") + 1, pl.col("y")), "round trip"),
        (tr.custom([], -pl.col("y"), -pl.col("y")), "increasing"),
        (tr.custom([pl.col("y").mean()], pl.col("y"), pl.col("y")), "collides"),
    ],
    ids=["wrong-inverse", "decreasing", "name-collision"],
)
def test_invalid_custom_transform(linear_panel, invalid, error):
    with pytest.raises(ValueError, match=error):
        tr.check_transform(invalid, linear_panel)


@pytest.mark.parametrize(
    "stages, error",
    [
        ([tr.scale(), tr.scale()], "Duplicate"),
        ([tr.scale(on="missing")], "unknown column"),
    ],
    ids=["duplicate-name", "missing-column"],
)
def test_invalid_pipeline(linear_panel, stages, error):
    with pytest.raises(ValueError, match=error):
        tr.fit_transforms(stages, linear_panel)


def test_log_rejects_nonfinite_results(linear_panel):
    negative = linear_panel.replace(frame=linear_panel.frame.with_columns(-pl.col("y")))
    with pytest.raises(ValueError, match="finite"):
        tr.fit_transforms([tr.log1p()], negative)
