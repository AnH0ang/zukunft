"""Joint forecasts and lag selection compared with statsmodels 0.15.0."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.models import VAR, VECM


@pytest.fixture
def prices():
    """Two related series and a common regressor over 48 training dates and four future dates."""
    rng = np.random.default_rng(42)
    price = rng.normal(size=(52, 1))
    walk = np.cumsum(rng.normal(size=48))
    y = np.column_stack((walk, 3 + 0.9 * walk + rng.normal(size=48))) + price[:48] * [0.2, 0.9]
    frame = pl.DataFrame(
        {
            "shop": "east",
            "item": np.repeat(["a", "b"], 52),
            "day": np.tile(np.arange(52), 2),
            "demand": np.vstack((y, np.zeros((4, 2)))).T.ravel(),
            "price": np.tile(price.ravel(), 2),
        }
    )
    return zk.Panel(
        frame.sample(fraction=1, shuffle=True, seed=2),
        keys=["shop", "item"],
        time="day",
        target="demand",
        known="price",
        freq="1i",
        cutoff=47,
    )


# VARResults.forecast_interval and VECMResults.predict with alpha=0.2 and future prices.
@pytest.mark.parametrize(
    "model, expected",
    [
        (
            VAR(2, trend="ct", known="price"),
            [
                [-10.392071956, -11.404547113, -9.379596800],
                [-10.232958317, -11.678900650, -8.787015984],
                [-10.050764478, -11.749192712, -8.352336243],
                [-9.917143546, -11.772615304, -8.061671789],
                [-6.172200156, -7.984741718, -4.359658594],
                [-6.231643325, -8.399013079, -4.064273571],
                [-5.862939935, -8.192343573, -3.533536297],
                [-5.472698659, -7.901080140, -3.044317178],
            ],
        ),
        (
            VECM(1, rank=1, deterministic="coli", known=["price"]),
            [
                [-10.701216426, -11.684376612, -9.718056240],
                [-10.896731612, -12.366638332, -9.426824892],
                [-11.033992233, -12.875911750, -9.192072717],
                [-11.174467798, -13.335419582, -9.013516014],
                [-6.561548168, -8.276193776, -4.846902560],
                [-7.034259279, -9.166544553, -4.901974006],
                [-6.981201040, -9.392976802, -4.569425278],
                [-6.845587108, -9.509776216, -4.181398001],
            ],
        ),
    ],
)
def test_joint_intervals_and_cutoff(prices, model, expected, tmp_path):
    fc = zk.Forecaster({"joint": model})
    assert fc.inputs(prices)["column"].to_list() == ["demand", "price"]
    fitted = fc.fit(prices, h=2)
    levels = zk.interval(0.8)
    pred = fitted.predict(h=4, quantiles=levels)
    np.testing.assert_allclose(pred.select("pred", "q0.1", "q0.9"), expected, atol=1e-8, rtol=0)

    changed = prices.replace(
        frame=prices.frame.reverse().with_columns(
            demand=pl.when(pl.col("day") >= 48).then(10000).otherwise("demand")
        )
    )
    assert_frame_equal(fc.forecast(changed, h=4, quantiles=levels), pred)
    fitted.save(tmp_path)
    restored = zk.load(tmp_path)
    selected = pl.col("item") == "b"
    assert_frame_equal(restored.predict(4, levels, where=selected), pred.filter(selected))

    # Observing both one-step forecasts advances the origin without changing the later means.
    ids = ["shop", "item", "day"]
    update = (
        prices.frame.join(pred.lazy().select(*ids, "pred"), on=ids, how="left")
        .with_columns(demand=pl.coalesce("pred", "demand"))
        .drop("pred")
        .filter(pl.col("day") >= 40)
    )
    next_pred = restored.predict(h=3, data=prices.replace(frame=update, cutoff=48))
    np.testing.assert_allclose(next_pred["pred"], pred.filter(pl.col("step") > 1)["pred"])


@pytest.mark.parametrize("ic, order", [("aic", 2), ("bic", 1), ("hqic", 1), ("fpe", 2)])
def test_select_order_refits_with_all_available_rows(prices, ic, order):
    # VAR.select_order(4, trend="n") and VAR.fit(selected_order, trend="n").
    expected = {
        1: [-10.713480233, -11.053728350, -5.195319465, -4.601289904],
        2: [-10.820948877, -11.192560877, -5.768323556, -5.412920613],
    }
    result = zk.Forecaster({"auto": VAR(4, ic=ic, trend="n")}).fit(prices, 2)
    assert result.insample()["day"].min() == order
    np.testing.assert_allclose(result.predict()["pred"], expected[order], atol=1e-8, rtol=0)


def test_vecm_restricted_intercept_without_lagged_differences(prices):
    # VECM(k_ar_diff=0, coint_rank=1, deterministic="ci").fit().fittedvalues
    fitted = zk.Forecaster({"restricted": VECM(0, deterministic="ci")}).fit(prices, 1)
    first = fitted.insample().filter(pl.col("day") <= 2).sort("day", "item")
    np.testing.assert_allclose(
        first["pred"], [-1.377975001, 1.803569665, -2.030793616, 1.212263947], atol=1e-8, rtol=0
    )


def test_rank_zero_and_differencing_give_the_same_forecast_paths(prices):
    method = zk.uncertainty.bootstrap(n=15, seed=23)
    var = VAR(1, trend="n", transforms=[zk.transforms.diff()])
    diff = zk.Forecaster({"var": var}, uncertainty=method).fit(prices, 3)
    vecm = zk.Forecaster({"vecm": VECM(1, rank=0)}, uncertainty=method).fit(prices, 3)
    levels = zk.interval(0.8)
    cols = ["pred", "q0.1", "q0.9"]
    np.testing.assert_allclose(
        diff.predict(quantiles=levels).select(cols), vecm.predict(quantiles=levels).select(cols)
    )
    paths = diff.sample(3, seed=2, data=prices)
    assert_frame_equal(paths, diff.sample(3, seed=2))
    assert paths.height == 18


def test_zero_lags_and_masked_labels(prices):
    fc = zk.Forecaster({"means": VAR(0)}, preprocessing=[zk.preprocessing.mask(18, 30)])
    result = fc.fit(prices, 1)
    labels = result.insample()
    assert not labels["day"].is_between(18, 30).any()
    means = labels.group_by("item").agg(pl.col("actual").mean()).sort("item")
    np.testing.assert_allclose(result.predict()["pred"], means["actual"])


def test_off_grid_future_rows_cannot_replace_the_final_lag_or_a_forecast_date(prices):
    fc = zk.Forecaster({"both": VAR(1, known="price")})
    scaled = prices.replace(
        frame=prices.frame.with_columns(day=2 * pl.col("day")), cutoff=94, freq="2i"
    )
    extra = scaled.frame.filter(pl.col("day").is_in([94, 96])).with_columns(
        day=pl.col("day") + 1, price=pl.lit(1000.0), demand=pl.lit(-1000.0)
    )
    shuffled = scaled.replace(frame=pl.concat([extra, scaled.frame]))
    assert_frame_equal(fc.forecast(shuffled, 2), fc.forecast(scaled, 2))


@pytest.mark.parametrize(
    "spec, changes, message",
    [
        (VAR(), {"lags": -1}, "lags"),
        (VAR(), {"lags": 0, "trend": "n"}, "zero lags"),
        (VAR(), {"ic": "mse"}, "ic"),
        (VECM(), {"rank": -1}, "rank"),
        (VECM(), {"diff_lags": 0.5}, "diff_lags"),
        (VECM(), {"deterministic": "cico"}, "deterministic"),
    ],
)
def test_invalid_specifications(spec, changes, message):
    with pytest.raises(ValueError, match=message):
        spec.replace(**changes)


@pytest.mark.parametrize(
    "model, message",
    [
        (VAR(48), "Too few"),
        (VAR(25), "Too few"),
        (VAR(known="other"), "declared"),
        (VECM(25), "Too few"),
        (VECM(rank=3), "rank"),
    ],
)
def test_invalid_training_design(prices, model, message):
    with pytest.raises(ValueError, match=message):
        zk.Forecaster({"joint": model}).fit(prices, 1)


def test_requires_aligned_keys_and_shared_numeric_regressors(prices):
    fc = zk.Forecaster({"joint": VAR(1, known="price")})
    frame = prices.frame
    a = pl.col("item") == "a"
    with pytest.raises(ValueError, match="two series"):
        fc.fit(prices.replace(frame=frame.filter(a)), 1)
    with pytest.raises(ValueError, match="aligned dates"):
        fc.fit(prices.replace(frame=frame.filter(a | (pl.col("day") > 0))), 1)
    with pytest.raises(ValueError, match="numeric"):
        fc.fit(prices.replace(frame=frame.with_columns(price=pl.lit("bad"))), 1)
    with pytest.raises(ValueError, match="shared"):
        fc.fit(prices.replace(frame=frame.with_columns(price=pl.col("price") + a)), 1)
    fitted = fc.fit(prices, 1)
    with pytest.raises(ValueError, match="exactly the series"):
        fitted.predict(data=prices.replace(frame=frame.with_columns(shop=pl.lit("west"))))
    missing = frame.with_columns(demand=pl.when(pl.col("day") != 47).then("demand"))
    with pytest.raises(ValueError, match="complete final"):
        fitted.predict(data=prices.replace(frame=missing))


def test_direct_fit_and_prediction_obey_declared_lead_times(prices):
    with pytest.raises(ValueError, match="declared"):
        VAR(known="price").fit(prices.replace(known=()), 2)
    limited = prices.replace(lead={"price": 1})
    fitted = VAR(known="price").fit(limited, 2)
    assert fitted.predict(limited, 1).height == 2
    with pytest.raises(ValueError, match="finite and shared"):
        fitted.predict(limited, 2)


@pytest.mark.parametrize(
    "model, message", [(VAR(2, ic="bic"), "nonsingular"), (VECM(), "linearly independent")]
)
def test_unidentified_joint_models(prices, model, message):
    constant = prices.replace(frame=prices.frame.with_columns(demand=pl.lit(0.0)))
    with pytest.raises(ValueError, match=message):
        zk.Forecaster({"joint": model}).fit(constant, 1)
