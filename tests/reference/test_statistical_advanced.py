"""Forecasts, intervals and model selection from StatsForecast 2.1.1."""

import numpy as np
import polars as pl
import pytest

from zukunft import models

# Five cycles of noisy quarterly sales.
# fmt: off
SALES = [
    104.7282, 101.527, 99.1084, 100.5288, 104.3961, 101.7407, 98.2931, 103.0854, 107.865,
    104.6908, 101.781, 103.9563, 110.8428, 105.0233, 105.1325, 106.6828, 111.1626, 108.6018,
    105.1527, 108.8153,
]
# fmt: on
DEMAND = [1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0, 1, 0]
INTERMITTENT = [0, 0, 4, 0, 2, 0, 0, 7, 0, 1]


def fit_and_predict(model, values, h=8, quantiles=(0.1, 0.9)):
    history = pl.DataFrame({"t": range(len(values)), "y": values}).with_columns(id=pl.lit(1))
    future = pl.DataFrame({"t": range(len(values), len(values) + h)}).with_columns(id=pl.lit(1))
    state = model.fit_frame(history, ["id"], "t", "y")
    forecast = model.predict_frame(state, future, ["id"], "t", list(quantiles))
    return state, future, forecast


def information_criterion(fit: dict, n: int) -> float:
    k = round(fit["aic"] / 2 + fit["loglik"])
    return fit["aic"] + 2 * k * (k + 1) / (n - k - 1)


# Point forecasts and central 50%, 80% and 95% limits at steps 1, 4 and 8.
@pytest.mark.parametrize(
    "model, values, selected, mse, loglik, aicc, expected",
    [
        pytest.param(
            models.Theta(method="standard", season=4),
            SALES,
            "STM",
            0.19690422777,
            None,
            None,
            [
                [113.3254, 112.6622, 114.0528, 111.9709, 114.7251, 111.2578, 115.1706],
                [109.2376, 108.0899, 110.2698, 107.2532, 111.0574, 106.3577, 111.7417],
                [110.1767, 108.681, 111.3649, 107.8704, 112.5285, 106.5609, 113.6105],
            ],
            id="theta",
        ),
        pytest.param(
            models.Theta(method="optimized", season=4),
            SALES,
            "OTM",
            0.12521780043,
            None,
            None,
            [
                [113.4916, 112.9234, 114.1149, 112.3311, 114.6909, 111.7201, 115.0726],
                [110.0661, 109.2037, 110.6735, 108.7168, 111.1645, 108.1888, 111.7403],
                [111.8974, 110.9692, 112.4231, 110.3398, 112.9722, 109.7176, 113.5322],
            ],
            id="optimized-theta",
        ),
        pytest.param(
            models.Theta(method="dynamic", season=4),
            SALES,
            "DSTM",
            0.23027303523,
            None,
            None,
            [
                [113.4197, 112.7081, 114.2, 111.9666, 114.9212, 111.2016, 115.3992],
                [109.312, 107.9881, 110.6392, 106.9905, 111.3629, 106.002, 112.1586],
                [110.1773, 108.6046, 111.6378, 107.5731, 113.1066, 106.0559, 114.4218],
            ],
            id="dynamic-theta",
        ),
        pytest.param(
            models.Theta(method="dynamic_optimized", season=4),
            SALES,
            "DOTM",
            0.21048115672,
            None,
            None,
            [
                [113.6625, 112.9515, 114.4424, 112.2104, 115.1631, 111.4459, 115.6408],
                [110.1042, 108.9028, 111.1677, 108.0635, 111.9867, 107.1614, 112.7063],
                [111.7492, 110.2244, 113.1174, 109.366, 114.3305, 107.9452, 115.4822],
            ],
            id="dynamic-optimized-theta",
        ),
        pytest.param(
            models.AutoTheta(season=4),
            SALES,
            "OTM",
            0.12521780043,
            None,
            None,
            [
                [113.4916, 112.9234, 114.1149, 112.3311, 114.6909, 111.7201, 115.0726],
                [110.0661, 109.2037, 110.6735, 108.7168, 111.1645, 108.1888, 111.7403],
                [111.8974, 110.9692, 112.4231, 110.3398, 112.9722, 109.7176, 113.5322],
            ],
            id="auto-theta-sales",
        ),
        pytest.param(
            models.AutoCES(season=4),
            SALES,
            "P",
            None,
            -30.921565607,
            72.50979788,
            [
                [113.321, 112.122, 114.432, 111.0645, 115.5151, 110.0228, 116.7592],
                [109.8813, 108.7099, 111.0234, 107.7116, 112.1308, 106.544, 113.2503],
                [111.3583, 110.1765, 112.5045, 109.174, 113.6208, 108.0092, 114.7533],
            ],
            id="auto-ces-sales",
        ),
        pytest.param(
            models.Holt(season=4),
            SALES,
            "ETS(A,A,N)",
            None,
            -48.977174425,
            112.24006314,
            [
                [108.9822, 106.8956, 111.0688, 105.0176, 112.9468, 102.9189, 115.0455],
                [110.2181, 108.1315, 112.3047, 106.2536, 114.1827, 104.1548, 116.2815],
                [111.8661, 109.7795, 113.9527, 107.9015, 115.8307, 105.8028, 117.9294],
            ],
            id="holt-sales",
        ),
        pytest.param(
            models.HoltWinters(season=4),
            SALES,
            "ETS(A,A,A)",
            None,
            -26.703046599,
            89.406093198,
            [
                [113.4911, 112.6805, 114.3017, 111.9509, 115.0313, 111.1355, 115.8467],
                [110.3046, 109.494, 111.1152, 108.7644, 111.8448, 107.949, 112.6602],
                [112.2021, 111.3914, 113.0127, 110.6618, 113.7423, 109.8465, 114.5576],
            ],
            id="holt-winters-sales",
        ),
        pytest.param(
            models.AutoETS(season=4),
            SALES,
            "ETS(A,A,A)",
            None,
            -26.703046599,
            89.406093198,
            [
                [113.4911, 112.6805, 114.3017, 111.9509, 115.0313, 111.1355, 115.8467],
                [110.3046, 109.494, 111.1152, 108.7644, 111.8448, 107.949, 112.6602],
                [112.2021, 111.3914, 113.0127, 110.6618, 113.7423, 109.8465, 114.5576],
            ],
            id="auto-ets-sales",
        ),
        pytest.param(
            models.AutoTheta(season=4),
            DEMAND,
            "STM",
            12.462651662,
            None,
            None,
            [
                [0.5598819, 0.1549722, 1.003974, -0.2670479, 1.414389, -0.702396, 1.68639],
                [0.5598819, 0.03077601, 1.057477, -0.3443104, 1.420528, -0.7165225, 1.937214],
                [0.5598819, 0.1180501, 1.111658, -0.3608693, 1.470848, -0.65544, 1.75292],
            ],
            id="auto-theta-demand",
        ),
        pytest.param(
            models.AutoCES(season=4),
            DEMAND,
            "F",
            None,
            -8.0196221241,
            30.039244248,
            [
                [1.355086, 0.9940109, 1.708508, 0.6859726, 2.05037, 0.3189418, 2.401764],
                [1.012493, 0.6356809, 1.390893, 0.3018183, 1.721947, -0.09628696, 2.120357],
                [1.705349, 1.276569, 2.147636, 0.8961179, 2.522873, 0.4405133, 2.938019],
            ],
            id="auto-ces-demand",
        ),
        pytest.param(
            models.AutoETS(season=4),
            DEMAND,
            "ETS(A,N,N)",
            None,
            -20.645237981,
            48.702240667,
            [
                [0.5717388, 0.1345102, 1.008968, -0.2590093, 1.402487, -0.6987808, 1.842259],
                [0.5717388, 0.1345102, 1.008968, -0.2590093, 1.402487, -0.6987808, 1.842259],
                [0.5717388, 0.1345101, 1.008968, -0.2590093, 1.402487, -0.6987809, 1.842259],
            ],
            id="auto-ets-demand",
        ),
        pytest.param(
            models.AutoTheta(season=4),
            INTERMITTENT,
            "OTM",
            30.600882746,
            None,
            None,
            [
                [1.891066, 0.2189879, 3.724949, -1.523749, 5.419764, -3.321523, 6.542992],
                [2.209883, -0.3342518, 4.433402, -1.906336, 5.906964, -3.69807, 7.731998],
                [2.634971, -0.2130438, 4.674428, -2.320148, 6.664285, -4.542752, 8.611192],
            ],
            id="auto-theta-intermittent",
        ),
        pytest.param(
            models.AutoCES(season=4),
            INTERMITTENT,
            "S",
            None,
            -8.3305074004,
            26.661014801,
            [
                [3.819342, 3.188434, 4.450612, 2.620138, 4.983917, 1.985225, 5.586856],
                [0.5188681, -0.1291172, 1.123468, -0.6841989, 1.680251, -1.30558, 2.362405],
                [1.471641, 0.8113079, 2.104702, 0.1922779, 2.716301, -0.4520413, 3.390441],
            ],
            id="auto-ces-intermittent",
        ),
        pytest.param(
            models.AutoETS(season=4),
            INTERMITTENT,
            "ETS(A,N,N)",
            None,
            -19.600455864,
            49.200911727,
            [
                [1.4, -0.5549546, 3.354955, -2.314475, 5.114475, -4.280799, 7.080799],
                [1.4, -0.5549547, 3.354955, -2.314475, 5.114475, -4.280799, 7.0808],
                [1.4, -0.5549547, 3.354955, -2.314475, 5.114475, -4.280799, 7.0808],
            ],
            id="auto-ets-intermittent",
        ),
    ],
)
def test_statsforecast_optimized(model, values, selected, mse, loglik, aicc, expected):
    quantiles = [0.25, 0.75, 0.1, 0.9, 0.025, 0.975]
    state, _, result = fit_and_predict(model, values, quantiles=quantiles)
    columns = ["pred", *(f"q{q}" for q in quantiles)]
    np.testing.assert_allclose(result[[0, 3, 7]].select(columns), expected, rtol=1e-3)
    fit = state.row(0, named=True)
    assert fit["selected"] == selected
    if mse is not None:
        # Theta minimizes scaled squared error.
        assert fit["levels"][4] == pytest.approx(mse, rel=1e-6)
    else:
        assert fit["loglik"] >= loglik - abs(loglik) * 1e-6
        assert information_criterion(fit, len(values)) <= aicc + abs(aicc) * 1e-6


@pytest.mark.parametrize(
    "periods, expected",
    [
        (
            [4],
            [
                [109.60921, 3.8069335, 113.41615, 112.11062, 114.72167],
                [110.08085, -0.16543057, 109.91542, 108.60989, 111.22095],
                [110.55248, -2.9673208, 107.58516, 106.27964, 108.89069],
                [111.02412, -0.68033987, 110.34378, 109.03825, 111.64931],
                [111.49576, 3.8069335, 115.30269, 113.99716, 116.60822],
                [111.96739, -0.16543057, 111.80196, 110.49643, 113.10749],
                [112.43903, -2.9673208, 109.47171, 108.16618, 110.77724],
                [112.91066, -0.68033987, 112.23032, 110.9248, 113.53585],
            ],
        ),
        (
            [4, 7],
            [
                [109.6822, 2.2381939, 111.92039, 111.18917, 112.65161],
                [110.1512, 0.84969906, 111.0009, 110.11258, 111.88922],
                [110.62021, -2.2218856, 108.39832, 107.37569, 109.42096],
                [111.08922, -0.55192548, 110.53729, 109.39506, 111.67952],
                [111.55822, 3.6906079, 115.24883, 113.99749, 116.50018],
                [112.02723, -0.84305978, 111.18417, 109.83165, 112.53669],
                [112.49624, -2.2906224, 110.20561, 108.7582, 111.65303],
                [112.96524, -2.309964, 110.65528, 109.11807, 112.19249],
            ],
        ),
    ],
    ids=["season-4", "seasons-4-7"],
)
def test_mstl_components(periods, expected):
    model = models.MSTL(season=periods)
    state, future, forecast = fit_and_predict(model, SALES)
    parts = model.predict_frame(state, future, ["id"], "t", components=True)
    actual = parts.select("trend", "seasonal").hstack(forecast.select("pred", "q0.1", "q0.9"))
    np.testing.assert_allclose(actual, expected, rtol=1e-3)


@pytest.mark.parametrize(
    "values, order, constant, aic, expected",
    [
        (
            SALES,
            [0, 0, 0, 0, 1, 1],
            True,
            57.448880087,
            [
                [113.00501, 111.51202, 114.498],
                [109.82644, 108.33345, 111.31942],
                [111.55657, 110.05449, 113.05866],
            ],
        ),
        (
            DEMAND,
            [1, 0, 0, 0, 0, 0],
            True,
            21.129633332,
            [
                [1.0379973, 0.58215948, 1.493835],
                [0.33153975, -0.36702617, 1.0301057],
                [0.47178376, -0.28671083, 1.2302783],
            ],
        ),
        (
            INTERMITTENT,
            [0, 0, 1, 0, 0, 0],
            True,
            45.722692856,
            [
                [1.1090909, -1.2316098, 3.4497915],
                [1.5181818, -1.6511419, 4.6875055],
                [1.5181818, -1.6511419, 4.6875055],
            ],
        ),
        (
            [2, 1, 3, 7, 6],
            [0, 0, 0, 0, 0, 0],
            False,
            31.117795021,
            [
                [0, -5.7025445, 5.7025445],
                [0, -5.7025445, 5.7025445],
                [0, -5.7025445, 5.7025445],
            ],
        ),
        (
            -np.arange(1, 25),
            [0, 1, 0, 0, 0, 0],
            True,
            np.nan,
            [
                [-25, -25, -25],
                [-28, -28, -28],
                [-32, -32, -32],
            ],
        ),
        (
            [7] * 16,
            [0, 0, 0, 0, 0, 0],
            True,
            np.nan,
            [
                [7, 7, 7],
                [7, 7, 7],
                [7, 7, 7],
            ],
        ),
    ],
    ids=["sales", "demand", "intermittent", "short", "decreasing", "constant"],
)
def test_auto_arima_orders(values, order, constant, aic, expected):
    state, _, result = fit_and_predict(models.AutoARIMA(season=4), values)
    fit = state.row(0, named=True)
    assert fit["levels"][:6] == order
    p, _, q, sp, _, sq = order
    assert (len(fit["params"]) > p + q + sp + sq) == constant
    if np.isfinite(aic):
        assert fit["aic"] == pytest.approx(aic, rel=1e-6)
    np.testing.assert_allclose(
        result[[0, 3, 7]].select("pred", "q0.1", "q0.9"), expected, rtol=1e-3
    )
