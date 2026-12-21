"""Small Optuna search spaces returning configured estimators and networks."""

from __future__ import annotations

from typing import Any

from .models import neural

__all__ = [
    "lightgbm",
    "xgboost",
    "catboost",
    "linear_regression",
    "ridge",
    "lasso",
    "elastic_net",
    "random_forest",
    "mlp",
    "nbeats",
    "nbeatsx",
    "nhits",
    "nlinear",
    "tide",
    "deepnpts",
    "mlpmultivariate",
    "softs",
    "softssharp",
    "timemixer",
    "tsmixer",
    "tsmixerx",
    "xlinear",
    "rnn",
    "lstm",
    "gru",
    "dilatedrnn",
    "deepar",
    "xlstm",
    "tcn",
    "bitcn",
    "timesnet",
    "tft",
    "vanillatransformer",
    "informer",
    "autoformer",
    "fedformer",
    "patchtst",
    "itransformer",
    "timexer",
    "kan",
    "rmok",
    "stemgnn",
    "hint",
]


def _boost(trial: Any) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 500, log=True),
    }


def lightgbm(trial: Any) -> Any:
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
        num_leaves=trial.suggest_int("num_leaves", 8, 128, log=True), **_boost(trial)
    )


def xgboost(trial: Any) -> Any:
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
    from xgboost import XGBRegressor

    return XGBRegressor(max_depth=trial.suggest_int("max_depth", 2, 12), **_boost(trial))


def catboost(trial: Any) -> Any:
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
        depth=trial.suggest_int("depth", 3, 10), verbose=False, **_boost(trial)
    )


def linear_regression(trial: Any) -> Any:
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


def ridge(trial: Any) -> Any:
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


def lasso(trial: Any) -> Any:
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


def elastic_net(trial: Any) -> Any:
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


def random_forest(trial: Any) -> Any:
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


def _settings(trial: Any) -> dict[str, Any]:
    return dict(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )


def mlp(trial: Any) -> neural.MLP:
    """Search context, width, dropout and learning rate for MLP.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    MLP
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = mlp(trial)
    ...     assert type(model).__name__ == "MLP"
    """
    return neural.MLP(**_settings(trial))


def nbeats(trial: Any) -> neural.NBEATS:
    """Search context, width, dropout and learning rate for NBEATS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NBEATS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = nbeats(trial)
    ...     assert type(model).__name__ == "NBEATS"
    """
    return neural.NBEATS(**_settings(trial))


def nbeatsx(trial: Any) -> neural.NBEATSx:
    """Search context, width, dropout and learning rate for NBEATSx.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NBEATSx
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = nbeatsx(trial)
    ...     assert type(model).__name__ == "NBEATSx"
    """
    return neural.NBEATSx(**_settings(trial))


def nhits(trial: Any) -> neural.NHITS:
    """Search context, width, dropout and learning rate for NHITS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NHITS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = nhits(trial)
    ...     assert type(model).__name__ == "NHITS"
    """
    return neural.NHITS(**_settings(trial))


def nlinear(trial: Any) -> neural.NLinear:
    """Search context, width, dropout and learning rate for NLinear.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NLinear
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = nlinear(trial)
    ...     assert type(model).__name__ == "NLinear"
    """
    return neural.NLinear(**_settings(trial))


def tide(trial: Any) -> neural.TiDE:
    """Search context, width, dropout and learning rate for TiDE.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TiDE
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tide(trial)
    ...     assert type(model).__name__ == "TiDE"
    """
    return neural.TiDE(**_settings(trial))


def deepnpts(trial: Any) -> neural.DeepNPTS:
    """Search context, width, dropout and learning rate for DeepNPTS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DeepNPTS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = deepnpts(trial)
    ...     assert type(model).__name__ == "DeepNPTS"
    """
    return neural.DeepNPTS(**_settings(trial))


def mlpmultivariate(trial: Any) -> neural.MLPMultivariate:
    """Search context, width, dropout and learning rate for MLPMultivariate.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    MLPMultivariate
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = mlpmultivariate(trial)
    ...     assert type(model).__name__ == "MLPMultivariate"
    """
    return neural.MLPMultivariate(**_settings(trial))


def softs(trial: Any) -> neural.SOFTS:
    """Search context, width, dropout and learning rate for SOFTS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    SOFTS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = softs(trial)
    ...     assert type(model).__name__ == "SOFTS"
    """
    return neural.SOFTS(**_settings(trial))


def softssharp(trial: Any) -> neural.SOFTSSharp:
    """Search context, width, dropout and learning rate for SOFTSSharp.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    SOFTSSharp
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = softssharp(trial)
    ...     assert type(model).__name__ == "SOFTSSharp"
    """
    return neural.SOFTSSharp(**_settings(trial))


def timemixer(trial: Any) -> neural.TimeMixer:
    """Search context, width, dropout and learning rate for TimeMixer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimeMixer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timemixer(trial)
    ...     assert type(model).__name__ == "TimeMixer"
    """
    return neural.TimeMixer(**_settings(trial))


def tsmixer(trial: Any) -> neural.TSMixer:
    """Search context, width, dropout and learning rate for TSMixer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TSMixer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tsmixer(trial)
    ...     assert type(model).__name__ == "TSMixer"
    """
    return neural.TSMixer(**_settings(trial))


def tsmixerx(trial: Any) -> neural.TSMixerx:
    """Search context, width, dropout and learning rate for TSMixerx.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TSMixerx
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tsmixerx(trial)
    ...     assert type(model).__name__ == "TSMixerx"
    """
    return neural.TSMixerx(**_settings(trial))


def xlinear(trial: Any) -> neural.XLinear:
    """Search context, width, dropout and learning rate for XLinear.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    XLinear
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = xlinear(trial)
    ...     assert type(model).__name__ == "XLinear"
    """
    return neural.XLinear(**_settings(trial))


def rnn(trial: Any) -> neural.RNN:
    """Search context, width, dropout and learning rate for RNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    RNN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = rnn(trial)
    ...     assert type(model).__name__ == "RNN"
    """
    return neural.RNN(**_settings(trial))


def lstm(trial: Any) -> neural.LSTM:
    """Search context, width, dropout and learning rate for LSTM.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    LSTM
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = lstm(trial)
    ...     assert type(model).__name__ == "LSTM"
    """
    return neural.LSTM(**_settings(trial))


def gru(trial: Any) -> neural.GRU:
    """Search context, width, dropout and learning rate for GRU.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    GRU
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = gru(trial)
    ...     assert type(model).__name__ == "GRU"
    """
    return neural.GRU(**_settings(trial))


def dilatedrnn(trial: Any) -> neural.DilatedRNN:
    """Search context, width, dropout and learning rate for DilatedRNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DilatedRNN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = dilatedrnn(trial)
    ...     assert type(model).__name__ == "DilatedRNN"
    """
    return neural.DilatedRNN(**_settings(trial))


def deepar(trial: Any) -> neural.DeepAR:
    """Search context, width, dropout and learning rate for DeepAR.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DeepAR
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = deepar(trial)
    ...     assert type(model).__name__ == "DeepAR"
    """
    return neural.DeepAR(**_settings(trial))


def xlstm(trial: Any) -> neural.xLSTM:
    """Search context, width, dropout and learning rate for xLSTM.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    xLSTM
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = xlstm(trial)
    ...     assert type(model).__name__ == "xLSTM"
    """
    return neural.xLSTM(**_settings(trial))


def tcn(trial: Any) -> neural.TCN:
    """Search context, width, dropout and learning rate for TCN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TCN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tcn(trial)
    ...     assert type(model).__name__ == "TCN"
    """
    return neural.TCN(**_settings(trial))


def bitcn(trial: Any) -> neural.BiTCN:
    """Search context, width, dropout and learning rate for BiTCN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    BiTCN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = bitcn(trial)
    ...     assert type(model).__name__ == "BiTCN"
    """
    return neural.BiTCN(**_settings(trial))


def timesnet(trial: Any) -> neural.TimesNet:
    """Search context, width, dropout and learning rate for TimesNet.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimesNet
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timesnet(trial)
    ...     assert type(model).__name__ == "TimesNet"
    """
    return neural.TimesNet(**_settings(trial))


def tft(trial: Any) -> neural.TFT:
    """Search context, width, dropout and learning rate for TFT.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TFT
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tft(trial)
    ...     assert type(model).__name__ == "TFT"
    """
    return neural.TFT(**_settings(trial))


def vanillatransformer(trial: Any) -> neural.VanillaTransformer:
    """Search context, width, dropout and learning rate for VanillaTransformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    VanillaTransformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = vanillatransformer(trial)
    ...     assert type(model).__name__ == "VanillaTransformer"
    """
    return neural.VanillaTransformer(**_settings(trial))


def informer(trial: Any) -> neural.Informer:
    """Search context, width, dropout and learning rate for Informer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    Informer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = informer(trial)
    ...     assert type(model).__name__ == "Informer"
    """
    return neural.Informer(**_settings(trial))


def autoformer(trial: Any) -> neural.Autoformer:
    """Search context, width, dropout and learning rate for Autoformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    Autoformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = autoformer(trial)
    ...     assert type(model).__name__ == "Autoformer"
    """
    return neural.Autoformer(**_settings(trial))


def fedformer(trial: Any) -> neural.FEDformer:
    """Search context, width, dropout and learning rate for FEDformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    FEDformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = fedformer(trial)
    ...     assert type(model).__name__ == "FEDformer"
    """
    return neural.FEDformer(**_settings(trial))


def patchtst(trial: Any) -> neural.PatchTST:
    """Search context, width, dropout and learning rate for PatchTST.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    PatchTST
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = patchtst(trial)
    ...     assert type(model).__name__ == "PatchTST"
    """
    return neural.PatchTST(**_settings(trial))


def itransformer(trial: Any) -> neural.iTransformer:
    """Search context, width, dropout and learning rate for iTransformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    iTransformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = itransformer(trial)
    ...     assert type(model).__name__ == "iTransformer"
    """
    return neural.iTransformer(**_settings(trial))


def timexer(trial: Any) -> neural.TimeXer:
    """Search context, width, dropout and learning rate for TimeXer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimeXer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timexer(trial)
    ...     assert type(model).__name__ == "TimeXer"
    """
    return neural.TimeXer(**_settings(trial))


def kan(trial: Any) -> neural.KAN:
    """Search context, width, dropout and learning rate for KAN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    KAN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = kan(trial)
    ...     assert type(model).__name__ == "KAN"
    """
    return neural.KAN(**_settings(trial))


def rmok(trial: Any) -> neural.RMoK:
    """Search context, width, dropout and learning rate for RMoK.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    RMoK
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = rmok(trial)
    ...     assert type(model).__name__ == "RMoK"
    """
    return neural.RMoK(**_settings(trial))


def stemgnn(trial: Any) -> neural.StemGNN:
    """Search context, width, dropout and learning rate for StemGNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    StemGNN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = stemgnn(trial)
    ...     assert type(model).__name__ == "StemGNN"
    """
    return neural.StemGNN(**_settings(trial))


def hint(trial: Any) -> neural.HINT:
    """Search context, width, dropout and learning rate for HINT.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    HINT
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = hint(trial)
    ...     assert type(model).__name__ == "HINT"
    """
    return neural.HINT(**_settings(trial))
