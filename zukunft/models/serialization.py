"""Native file formats for optional estimators and neural network weights."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from catboost import CatBoost
    from lightgbm import Booster as LightGBMBooster
    from xgboost.core import Booster as XGBooster

    from .neural import Neural
    from .neural.module import ForecastModule
    from .neural.training import FittedNetwork

type NetworkConfig = tuple[Neural, int, int, int, tuple[int, int, int], tuple[int, ...]]
type BoosterReference = tuple[str, str] | tuple[str, str, str]
type NetworkReference = tuple[str, str, *NetworkConfig]
type NativeModel = LightGBMBooster | XGBooster | CatBoost | ForecastModule


def save_booster(model: object, root: Path, directory: Path, index: int) -> BoosterReference | None:
    """Save trained boosters without importing optional libraries during pickling."""
    cls = type(model)
    if cls.__name__ == "Booster" and cls.__module__.startswith(("lightgbm.", "xgboost.")):
        library = cls.__module__.partition(".")[0]
        suffix = "txt" if library == "lightgbm" else "ubj"
        relative = directory / f"{index}.{suffix}"
        (root / directory).mkdir(exist_ok=True, parents=True)
        cast("LightGBMBooster | XGBooster", model).save_model(str(root / relative))
        return library, relative.as_posix()
    if cls.__module__ == "catboost.core" and cls.__name__ in (
        "CatBoostRegressor",
        "CatBoostClassifier",
    ):
        estimator = cast("CatBoost", model)
        if estimator.is_fitted():
            relative = directory / f"{index}.cbm"
            (root / directory).mkdir(exist_ok=True, parents=True)
            estimator.save_model(str(root / relative))
            return "catboost", relative.as_posix(), cls.__name__
    return None


def save_network(
    payload: object, root: Path, relative: Path
) -> tuple[int, NetworkReference] | None:
    """Store network weights separately and retain the arguments needed to rebuild it."""
    cls = type(payload)
    if cls.__module__ != "zukunft.models.neural.training" or cls.__name__ != "FittedNetwork":
        return None
    import torch

    fitted = cast("FittedNetwork", payload)
    network = fitted.network
    weights = relative.with_suffix(".pt")
    torch.save(network.state_dict(), root / weights)
    channels = len(fitted.ids) if network.spec.multivariate else 1
    return id(network), (
        "torch",
        weights.as_posix(),
        network.spec,
        fitted.c,
        fitted.h,
        channels,
        network.role_sizes,
        network.limits,
    )


def load_native(
    kind: str, file: Path, config: tuple[()] | tuple[str] | NetworkConfig
) -> NativeModel:
    """Restore a model from its library’s native file format."""
    if kind == "lightgbm":
        import lightgbm

        return lightgbm.Booster(model_file=str(file))
    if kind == "xgboost":
        import xgboost

        return xgboost.Booster(model_file=str(file))
    if kind == "catboost" and len(config) == 1:
        import catboost

        return getattr(catboost, config[0])().load_model(str(file))
    if kind == "torch" and len(config) == 6:
        import torch

        from .neural.module import ForecastModule

        weights = torch.load(file, map_location="cpu", weights_only=True)
        return ForecastModule.from_weights(*config, weights=weights)
    raise ValueError(f"Unknown saved model format {kind!r}")
