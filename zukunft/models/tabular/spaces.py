"""Optuna search spaces for tabular estimators."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from optuna.trial import BaseTrial
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
    from xgboost.sklearn import XGBRegressor


def lightgbm(trial: BaseTrial) -> LGBMRegressor:
    """Search gradient boosting with leaf-wise growth.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    LGBMRegressor
        An unfitted regressor for a tabular model.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna") and find_spec("lightgbm"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'num_leaves': 32, 'n_estimators': 100, 'learning_rate': 0.05})
    ...     model = lightgbm(trial)
    ...     assert type(model).__name__ == "LGBMRegressor"
    """
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        num_leaves=trial.suggest_int("num_leaves", 8, 128, log=True),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        n_estimators=trial.suggest_int("n_estimators", 50, 500, log=True),
    )


def xgboost(trial: BaseTrial) -> XGBRegressor:
    """Search tree depth and boosting rate.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    XGBRegressor
        An unfitted regressor for a tabular model.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna") and find_spec("xgboost"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'max_depth': 5, 'n_estimators': 100, 'learning_rate': 0.05})
    ...     model = xgboost(trial)
    ...     assert type(model).__name__ == "XGBRegressor"
    """
    from xgboost.sklearn import XGBRegressor

    return XGBRegressor(
        max_depth=trial.suggest_int("max_depth", 2, 12),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        n_estimators=trial.suggest_int("n_estimators", 50, 500, log=True),
    )


def catboost(trial: BaseTrial) -> CatBoostRegressor:
    """Search symmetric tree depth, rounds and rate.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    CatBoostRegressor
        An unfitted regressor for a tabular model.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna") and find_spec("catboost"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'depth': 5, 'n_estimators': 100, 'learning_rate': 0.05})
    ...     model = catboost(trial)
    ...     assert type(model).__name__ == "CatBoostRegressor"
    """
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        depth=trial.suggest_int("depth", 3, 10),
        verbose=False,
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        n_estimators=trial.suggest_int("n_estimators", 50, 500, log=True),
    )


def linear_regression(trial: BaseTrial) -> LinearRegression:
    """Search whether to include a regression intercept.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    LinearRegression
        An unfitted regressor for a tabular model.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna") and find_spec("sklearn"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'fit_intercept': True})
    ...     model = linear_regression(trial)
    ...     assert type(model).__name__ == "LinearRegression"
    """
    from sklearn.linear_model import LinearRegression

    return LinearRegression(fit_intercept=trial.suggest_categorical("fit_intercept", [True, False]))


def ridge(trial: BaseTrial) -> Ridge:
    """Search the squared-coefficient penalty.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    Ridge
        An unfitted regressor for a tabular model.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna") and find_spec("sklearn"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'alpha': 0.1})
    ...     model = ridge(trial)
    ...     assert type(model).__name__ == "Ridge"
    """
    from sklearn.linear_model import Ridge

    return Ridge(alpha=trial.suggest_float("alpha", 1e-5, 100, log=True))


def lasso(trial: BaseTrial) -> Lasso:
    """Search the absolute-coefficient penalty.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    Lasso
        An unfitted regressor for a tabular model.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna") and find_spec("sklearn"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'alpha': 0.1})
    ...     model = lasso(trial)
    ...     assert type(model).__name__ == "Lasso"
    """
    from sklearn.linear_model import Lasso

    return Lasso(alpha=trial.suggest_float("alpha", 1e-5, 10, log=True))


def elastic_net(trial: BaseTrial) -> ElasticNet:
    """Search the strength and mixture of linear penalties.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    ElasticNet
        An unfitted regressor for a tabular model.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna") and find_spec("sklearn"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'alpha': 0.1, 'l1_ratio': 0.5})
    ...     model = elastic_net(trial)
    ...     assert type(model).__name__ == "ElasticNet"
    """
    from sklearn.linear_model import ElasticNet

    return ElasticNet(
        alpha=trial.suggest_float("alpha", 1e-5, 10, log=True),
        l1_ratio=trial.suggest_float("l1_ratio", 0.05, 1),
    )


def random_forest(trial: BaseTrial) -> RandomForestRegressor:
    """Search forest size, leaf support and feature subsampling.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    RandomForestRegressor
        An unfitted regressor for a tabular model.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna") and find_spec("sklearn"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'n_estimators': 100, 'min_samples_leaf': 2, 'max_features': 0.8})
    ...     model = random_forest(trial)
    ...     assert type(model).__name__ == "RandomForestRegressor"
    """
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(
        n_estimators=trial.suggest_int("n_estimators", 50, 500, log=True),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 16),
        max_features=trial.suggest_float("max_features", 0.3, 1),
    )
