"""Generate automatic and fixed order ARIMA estimates in the reference environment."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import polars as pl
from advanced import DATA, competitions
from statsforecast import models
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA


def automatic(panel: Mapping[str, np.ndarray]) -> None:
    records = []
    holdouts = competitions(panel)
    for key, y in panel.items():
        p, target = holdouts.get(key, (4, None))
        h = 8 if target is None else len(target)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", UserWarning)
            estimator = models.AutoARIMA(season_length=p).fit(y)
            result = estimator.predict(h, level=[80])
        state = estimator.model_
        order = state["arma"]
        records.append(
            dict(
                series=key,
                season=p,
                h=h,
                y=y.tolist(),
                target=target.tolist() if target is not None else None,
                order=[int(order[i]) for i in [0, 5, 1, 2, 6, 3]],
                params=list(state["coef"].values()),
                constant=bool(state["coef"].keys() & {"drift", "intercept"}),
                loglik=state["loglik"],
                aic=state["aic"],
                aicc=state.get("aicc"),
                lower=result["lo-80"].tolist(),
                upper=result["hi-80"].tolist(),
                pred=result["mean"].tolist(),
            )
        )
    pl.DataFrame(records, infer_schema_length=None).write_parquet(DATA / "auto_arima.parquet")


def seasonal_orders() -> None:
    """Compare integrated, moving-average and multiplicative seasonal fits."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=72)
    y = 10.0 + np.arange(72) * 0.04 + 2.0 * x + rng.normal(size=72)
    records = []
    for order, seasonal in (
        ((2, 0, 0), (0, 0, 0)),
        ((0, 0, 2), (0, 0, 0)),
        ((2, 0, 1), (0, 0, 0)),
        ((0, 0, 0), (1, 0, 0)),
        ((0, 0, 0), (0, 1, 1)),
        ((1, 0, 0), (1, 0, 0)),
        ((1, 1, 0), (0, 1, 1)),
    ):
        for known in (False, True):
            estimator = models.ARIMA(order=order, seasonal_order=seasonal, season_length=4).fit(
                y, X=x[:, None] if known else None
            )
            result = estimator.predict(8, X=x[:8, None] if known else None, level=[80])
            state = estimator.model_
            records.append(
                dict(
                    source="statsforecast",
                    method="css-ml",
                    order=list(order),
                    seasonal=list(seasonal),
                    known=known,
                    y=y.tolist(),
                    x=x.tolist(),
                    params=list(state["coef"].values()),
                    loglik=state["loglik"],
                    aic=state["aic"],
                    pred=result["mean"].tolist(),
                    lower=result["lo-80"].tolist(),
                    upper=result["hi-80"].tolist(),
                )
            )
            # Use an independently implemented optimizer and concentrate out the
            # innovation scale so the stopping rule measures the same likelihood.
            ref = ARIMA(
                y,
                exog=x[:, None] if known else None,
                order=order,
                seasonal_order=(*seasonal, 4),
                concentrate_scale=True,
            ).fit(method_kwargs={"method": "nm", "maxiter": 5000, "xtol": 1e-10, "ftol": 1e-10})
            if not ref.mle_retvals["converged"]:
                raise ValueError(f"statsmodels did not converge for {order}, {seasonal}, {known}")
            params = dict(zip(ref.param_names, ref.params, strict=True))
            coefficients = [v for k, v in params.items() if k.startswith(("ar.", "ma."))]
            coefficients.extend(params[k] for k in ("const", "x1") if k in params)
            forecast = ref.get_forecast(8, exog=x[:8, None] if known else None)
            bounds = np.asarray(forecast.conf_int(alpha=0.2))
            records.append(
                dict(
                    source="statsmodels",
                    method="ml",
                    order=list(order),
                    seasonal=list(seasonal),
                    known=known,
                    y=y.tolist(),
                    x=x.tolist(),
                    params=coefficients,
                    loglik=ref.llf,
                    aic=ref.aic,
                    pred=forecast.predicted_mean.tolist(),
                    lower=bounds[:, 0].tolist(),
                    upper=bounds[:, 1].tolist(),
                )
            )
    pl.DataFrame(records).write_parquet(DATA / "seasonal_arima.parquet")


def joint_regression() -> None:
    """Capture sparse AR and automatic ARIMA fits with two future regressors."""
    rng = np.random.default_rng(42)
    n, h = 72, 8
    price = rng.normal(size=n + h)
    promo = rng.integers(0, 2, size=n + h).astype(float)
    design = np.column_stack([price, promo])
    y = 10.0 + np.arange(n) * 0.04 + 2.0 * price[:n] - 3.0 * promo[:n] + rng.normal(size=n)
    rows = []
    for period in (1, 4, 7, 12):
        identity = dict(price=price.tolist(), promo=promo.tolist(), y=y.tolist(), period=period)
        for known in (False, True):
            lags = [1] if period == 1 else [1, period]
            ar = AutoReg(y, lags=lags, exog=design[:n] if known else None).fit()
            prediction = ar.get_prediction(
                start=n, end=n + h - 1, exog_oos=design[n:] if known else None
            )
            intervals = np.asarray(prediction.conf_int(alpha=0.2))
            rows.append(
                dict(
                    **identity,
                    model="AutoRegressive",
                    source="statsmodels",
                    known=known,
                    lags=lags,
                    loglik=ar.llf,
                    params=ar.params.tolist(),
                    fitted=ar.fittedvalues.tolist(),
                    pred=prediction.predicted_mean.tolist(),
                    lower=intervals[:, 0].tolist(),
                    upper=intervals[:, 1].tolist(),
                )
            )
            estimator = models.AutoARIMA(season_length=period).fit(
                y, X=design[:n] if known else None
            )
            forecast = estimator.predict(h, X=design[n:] if known else None, level=[80])
            state = estimator.model_
            rows.append(
                dict(
                    **identity,
                    model="AutoARIMA",
                    source="statsforecast",
                    known=known,
                    order=[int(state["arma"][i]) for i in [0, 5, 1, 2, 6, 3]],
                    loglik=state["loglik"],
                    aic=state["aic"],
                    params=list(state["coef"].values()),
                    pred=forecast["mean"].tolist(),
                    lower=forecast["lo-80"].tolist(),
                    upper=forecast["hi-80"].tolist(),
                )
            )
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(DATA / "regression.parquet")


if __name__ == "__main__":
    source = pl.read_parquet(DATA / "statistical.parquet").filter(pl.col("model") == "Naive")
    automatic({r["series"]: np.array(r["y"]) for r in source.iter_rows(named=True)})
    seasonal_orders()
    joint_regression()
