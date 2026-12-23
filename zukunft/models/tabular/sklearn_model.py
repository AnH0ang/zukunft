"""One regression of contemporaneous targets on known inputs per series."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from attrs import frozen

from zukunft.models.capabilities import Capabilities
from zukunft.models.window import Window, WindowModel

from .adapter import Estimator
from .estimators import adapter


@frozen(eq=False)
class _Regression:
    estimator: Estimator
    fitted: np.ndarray

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Apply the fitted predictor directly to the new rows."""
        assert x is not None
        return {"pred": adapter(self.estimator).predict(x)}

    def insample(self) -> np.ndarray:
        """Return the fitted values on historical regressors."""
        return self.fitted


@frozen
class SklearnModel(WindowModel):
    """Fit one independent regression per series using known inputs at each date.

    Each training row pairs the target with the known inputs for the same
    date. The fitted estimator predicts each future date directly from its
    inputs, so you can change the horizon or future covariates without
    refitting.

    Parameters
    ----------
    estimator
        An estimator with fit(X, y) and predict(X) methods. Cloned before fitting.
    known
        One or more numeric inputs available through the forecast horizon.
    transforms
        Reversible target transforms.

    Returns
    -------
    SklearnModel
        A local point forecaster. Use conformal calibration for intervals.

    References
    ----------
    [Fabian Pedregosa et al. (2011). "Scikit-learn: Machine Learning in
    Python"](https://www.jmlr.org/papers/v12/pedregosa11a.html).
    """

    estimator: Estimator

    def __attrs_post_init__(self) -> None:
        """Require a regression interface and an explicit set of covariates."""
        if not self.known:
            raise ValueError("SklearnModel requires at least one known input")
        if not all(callable(getattr(self.estimator, name, None)) for name in ("fit", "predict")):
            raise TypeError("SklearnModel requires an estimator with fit and predict")

    @property
    def capabilities(self) -> Capabilities:
        """Support arbitrary horizons and point predictions."""
        return super().capabilities.replace(quantiles=False)

    def fit_window(self, window: Window, h: int) -> _Regression:
        """Clone the regressor and train it on aligned historical rows."""
        assert window.x is not None
        estimator = adapter(self.estimator).clone()
        estimator.fit(window.x.copy(), window.y.copy())
        return _Regression(estimator, adapter(estimator).predict(window.x))
