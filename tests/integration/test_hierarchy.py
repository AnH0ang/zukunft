import polars as pl
import pytest

import zukunft as zk


@pytest.mark.parametrize(
    "method", ["bottom_up", "ols", "wls_struct", "wls_var", "mint_shrink", "top_down", "middle_out"]
)
def test_additive(method):
    df = pl.DataFrame(
        {
            "region": [1] * 16 + [2] * 8,
            "store": [1] * 8 + [2] * 8 + [3] * 8,
            "t": list(range(8)) * 3,
            "y": [i * i + 1.0 for i in range(24)],
        }
    )
    p = zk.Panel(df, keys=["region", "store"], target="y", freq="1i", time="t")
    hier = zk.Hierarchy([], ["region"], ["region", "store"])
    levels = p.aggregate(hier)
    assert hier.matrix(p).height == 9
    spec = zk.Forecaster(
        {"a": zk.models.Naive()},
        adjustments=[zk.adjustments.reconcile(hier, method=method, level=["region"])],
    )
    out = spec.forecast(levels, 2)
    assert len(out) == 12
    assert out.filter(pl.col("t") == 8).group_by("level").agg(pl.col("pred").sum())[
        "pred"
    ].to_list() == pytest.approx([sum(df["y"][7::8])] * 3, rel=1e-5)


def grouped_panel():
    df = pl.DataFrame(
        {
            "store": ["A"] * 26 + ["B"] * 26,
            "category": (["x"] * 13 + ["y"] * 13) * 2,
            "region": ["north"] * 26 + ["south"] * 26,
            "t": list(range(13)) * 4,
            "y": [i * i / 100 + 1 for i in range(52)],
            "price": [2.0, 3.0, 5.0, 4.0] * 13,
            "visits": list(range(52)),
        }
    )
    return zk.Panel(
        df,
        keys=["store", "category"],
        time="t",
        target="y",
        freq="1i",
        static=["region"],
        known=["price"],
        observed=["visits"],
    ).as_of(10)


def test_crossed_and_static_dimensions():
    p = grouped_panel()
    hier = zk.Hierarchy([], ["region"], ["category"], p.keys)
    grouped = p.aggregate(hier, covariates={"price": "mean", "visits": pl.col("visits").max()})
    df = grouped.frame.collect()
    assert df.height == 9 * 13
    assert grouped.static == ()
    assert hier.matrix(grouped).equals(hier.matrix(p))
    total = df.filter((pl.col("t") == 2) & (pl.col("level") == "total"))
    assert total["price"].item() == pytest.approx(3.5)
    assert total["visits"].item() == 41
    assert total["region"].item() is None
    with pytest.raises(ValueError, match="nested"):
        zk.adjustments.reconcile(hier, "top_down")
    fitted = zk.Forecaster(
        {"a": zk.models.Naive()}, adjustments=[zk.adjustments.reconcile(hier, "ols")]
    ).fit(grouped, 2)
    assert fitted.missing().is_empty()
    out = fitted.predict()
    assert out.height == 18
    assert out["pred"].null_count() == 0


def test_structurally_absent_covariates():
    p = grouped_panel()
    hier = zk.Hierarchy([], ["store"], p.keys)
    grouped = p.aggregate(hier)
    assert grouped.frame.filter(pl.col("level") == "total").collect()["price"].null_count() == 13
    spec = zk.Forecaster({"a": zk.models.Naive()}, adjustments=[zk.adjustments.reconcile(hier)])
    fitted = spec.fit(grouped, 2)
    assert fitted.missing().is_empty()
    assert fitted.predict().height == 14
    roles = zk.Forecaster({"x": zk.models.ARIMA(known=["price"])}).inputs(grouped)
    assert roles.filter(pl.col("column") == "price")["bottom_only"].item() is True
    broken = p.replace(
        frame=p.frame.with_columns(pl.when(pl.col("t") != 12).then(pl.col("price")).alias("price"))
    )
    missing = spec.fit(broken.aggregate(hier), 2).missing()
    assert missing.height == 4
    assert missing["level"].unique().to_list() == ["store/category"]


def test_reconcile_paths_then_quantiles():
    p = grouped_panel()
    hier = zk.Hierarchy([], ["store"], p.keys)
    panel = p.aggregate(hier, covariates={"price": "mean"})
    fc = zk.Forecaster(
        {"a": zk.models.Naive()}, adjustments=[zk.adjustments.reconcile(hier, "bottom_up")]
    )
    fitted = fc.fit(panel, h=2, quantiles=[0.1, 0.9])
    pred = fitted.predict()
    paths = fitted.sample(500)
    assert paths.height == pred.height * 500
    levels = paths.group_by("level", "sample", "step").agg(pl.col("pred").sum())
    assert levels.group_by("sample", "step").agg(pl.col("pred").std())["pred"].max() < 1e-10
    from polars.testing import assert_frame_equal

    keys = ["level", "store", "category", "step"]
    expected = paths.group_by(keys).agg(
        pl.col("pred").quantile(0.1, interpolation="linear").alias("q0.1"),
        pl.col("pred").quantile(0.9, interpolation="linear").alias("q0.9"),
    )
    assert_frame_equal(pred.select(*keys, "q0.1", "q0.9").sort(keys), expected.sort(keys))


def test_tabular_null_keys_survive_aggregation():
    import numpy as np

    class Lag:
        def fit(self, X, y):
            self.length = len(y)

        def predict(self, X):
            return np.asarray(X[:, -1], dtype=float)

    p = grouped_panel()
    hier = zk.Hierarchy([], ["store"], p.keys)
    levels = p.aggregate(hier, covariates={"price": "mean"})
    m = zk.models.Recursive(Lag(), features=[zk.lag("y", 1)], exclude=["region"])
    train = m.training_frame(levels).collect()
    assert train.height == 70
    result = m.fit(levels, 2).predict(levels.extend(2), 2)
    assert result.height == 14
    assert result["pred"].null_count() == 0


@pytest.mark.parametrize("method", ["bottom_up", "ols", "wls_struct"])
def test_bare_frame_per_model_and_missing_levels(method):
    p = grouped_panel()
    hier = zk.Hierarchy([], ["store"], p.keys)
    panel = p.aggregate(hier, covariates={"price": "mean"})
    fc = zk.Forecaster({"a": zk.models.Constant(-2), "b": zk.models.Constant(1)})
    pred = fc.forecast(panel, 2)
    stage = zk.adjustments.reconcile(hier, method, nonnegative=True)
    eager = stage.apply(pred)
    assert eager.equals(stage.apply(pred.lazy()).collect())
    assert eager.filter(pl.col("model") == "a")["pred"].sum() == 0
    assert eager.filter(pl.col("model") == "b")["pred"].min() > 0
    broken = pred.filter((pl.col("level") != "total") | (pl.col("model") == "b"))
    with pytest.raises(ValueError, match="every series"):
        stage.apply(broken)


def test_conformal_paths_stay_coherent():
    p = grouped_panel()
    hier = zk.Hierarchy([], ["region"], p.keys)
    panel = p.aggregate(hier, covariates={"price": "mean"})
    fc = zk.Forecaster(
        {"a": zk.models.Naive()},
        adjustments=[zk.adjustments.reconcile(hier, "ols")],
        uncertainty=zk.uncertainty.conformal(cv=2),
    )
    state = fc.fit(panel, h=2, quantiles=[0.2, 0.8])
    paths = state.sample(15, dependence="independent")
    level_totals = paths.group_by("level", "sample", "step").agg(pl.col("pred").sum())
    assert level_totals.group_by("sample", "step").agg(pl.col("pred").std())["pred"].max() < 1e-10
    assert state.predict()["q0.8"].is_finite().all()


def test_sparse_projection_on_many_bottom_series():
    count = 10_000
    hier = zk.Hierarchy([], ["id"])
    frame = pl.DataFrame(
        {
            "id": [None, *range(count)],
            "level": ["total", *(["id"] * count)],
            "pred": [0.0, *([1.0] * count)],
        }
    )
    result = zk.adjustments.reconcile(hier, "wls_struct").apply(frame)
    assert result["pred"][0] == pytest.approx(count / 2)
    assert result["pred"][1:].to_list() == pytest.approx([0.5] * count)


@pytest.mark.parametrize(
    "levels,message",
    [
        ((["id"], ["id"]), "unique levels"),
        (([], ["total"], ["id"]), "level labels"),
        ((["id", "id"],), "Duplicate column"),
    ],
)
def test_invalid_hierarchy(levels, message):
    with pytest.raises(ValueError, match=message):
        zk.Hierarchy(*levels)


def test_weighted_aggregates_and_validation():
    base = grouped_panel()
    p = base.replace(frame=base.frame.with_columns(w=pl.lit(2.5)), weight="w")
    hier = zk.Hierarchy([], p.keys)
    alternative = hier.replace(levels=[[], ["store"], p.keys])
    levels = p.aggregate(hier, covariates={"w": "sum"})
    assert levels.weight == "w"
    totals = levels.frame.filter(pl.col("level") == "total").collect()
    assert totals["w"].to_list() == [10.0] * len(totals)
    with pytest.raises(ValueError, match="created the aggregate"):
        alternative.matrix(levels)
    with pytest.raises(ValueError, match="Unknown aggregation"):
        p.aggregate(hier, covariates={"price": "bogus"})
    with pytest.raises(ValueError, match="panel.keys"):
        p.aggregate(zk.Hierarchy([], ["store"]))
    with pytest.raises(ValueError, match="non-grouping"):
        p.aggregate(hier, covariates={"store": "first"})


def test_reconcile_requires_valid_method_and_data():
    hier = zk.Hierarchy([], ["id"])
    frame = pl.DataFrame({"id": [1], "pred": [1.0]})
    with pytest.raises(ValueError, match="Unknown reconciliation"):
        zk.adjustments.reconcile(hier, "missing")
    with pytest.raises(ValueError, match="shares"):
        zk.adjustments.reconcile(hier, "top_down", shares="missing")
    with pytest.raises(ValueError, match="intermediate"):
        zk.adjustments.reconcile(hier, "middle_out", level=["id"])
    with pytest.raises(ValueError, match="fitted history"):
        zk.adjustments.reconcile(hier, "top_down").apply(frame)
    with pytest.raises(ValueError, match="sample paths"):
        zk.adjustments.reconcile(hier).apply(frame.with_columns(pl.lit(0.5).alias("q0.1")))
    with pytest.raises(ValueError, match="level column"):
        zk.adjustments.reconcile(hier).apply(frame)


def test_single_level_projection_is_identity():
    frame = pl.DataFrame({"id": [1, 2], "level": ["id", "id"], "pred": [7.0, 8.0]})
    stage = zk.adjustments.reconcile(zk.Hierarchy(["id"]), "ols")
    assert stage.apply(frame).equals(frame)
    assert stage.apply(frame.clear()).equals(frame.clear())


@pytest.mark.parametrize("method", ["bottom_up", "ols"])
def test_reject_orphaned_aggregate_with_same_node_count(method):
    hier = zk.Hierarchy([], ["store"], ["store", "item"])
    frame = pl.DataFrame(
        {
            "store": [None, "other", "A"],
            "item": [None, None, "x"],
            "level": ["total", "store", "store/item"],
            "pred": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(ValueError, match="every series"):
        zk.adjustments.reconcile(hier, method).apply(frame)


def test_mint_degenerate_residuals():
    # The only store is also the grand total, so both constraint errors
    # move together. The projection must handle a singular covariance.
    hier = zk.Hierarchy([], ["store"], ["store", "item"])
    rows = pl.DataFrame(
        {"store": [1] * 4, "item": [1, 1, 2, 2], "t": [0, 1] * 2, "y": [1.0, 2.0] * 2}
    )
    p = zk.Panel(rows, keys=["store", "item"], time="t", target="y", freq="1i").aggregate(hier)
    stage = zk.adjustments.reconcile(hier, "mint_shrink")
    fit = zk.Forecaster({"m": zk.models.Constant(1)}).fit(p, 1)
    result = stage.apply(fit.predict(), fitted=fit)
    assert result.group_by("level").agg(pl.col("pred").sum())["pred"].to_list() == [2.0] * 3

    # Naive consumes the first observation, leaving only one aligned error.
    short = zk.Forecaster({"m": zk.models.Naive()}).fit(p, 1)
    with pytest.raises(ValueError, match="two aligned residuals"):
        stage.apply(short.predict(), fitted=short)
