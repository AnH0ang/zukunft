"""Compiled numerical kernels for contiguous forecasting windows."""

type _Vector = list[float]
type _Pair = tuple[_Vector, _Vector]

__version__: str

def smoothing(y: _Vector, alpha: float) -> float: ...
def kalman(
    matrices: tuple[_Vector, _Vector, _Vector, _Vector],
    intercepts: _Pair,
    prior: _Pair,
    observations: _Vector | None,
    steps: int,
    burn: int,
    store: bool,
) -> tuple[float, _Pair, _Pair]: ...
def ardl_fit(
    y: _Vector, x: list[_Vector], lags: int, order: int, trend: str, causal: bool
) -> tuple[_Vector, _Vector, float]: ...
def ardl_predict(
    coefficients: _Vector,
    y: _Vector,
    x: list[_Vector],
    lags: int,
    order: int,
    trend: str,
    causal: bool,
    h: int,
) -> _Pair: ...
def stl_seasonal(y: _Vector, season: int, inner: int, outer: int) -> _Vector: ...
def arar_fit(
    y: _Vector, max_ar_depth: int | None, max_lag: int | None, safe: bool
) -> tuple[_Vector, float, float, _Vector]: ...
def arar_predict(
    y: _Vector, coefficients: _Vector, intercept: float, sigma: float, h: int
) -> _Pair: ...
def arps_curves(t: _Vector, params: list[_Vector], cumulative: bool) -> list[_Vector]: ...
def permute_samples(draws: _Vector, ranks: _Vector, groups: list[int], n: int) -> _Vector: ...
def prophet_step(
    columns: list[_Vector], y: _Vector, scales: _Vector, tau: float, variance: float
) -> _Vector: ...
def stl_components(y: _Vector, season: int, seasonal: int, inner: int, outer: int) -> _Pair: ...
