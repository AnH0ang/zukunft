"""Read specification and model names used by older saved forecasts."""

from __future__ import annotations

import sys
from dataclasses import fields
from typing import Any

# Old spec files store import paths. Keep those names out of the live API.
MODULES = {
    "engine": "forecaster.engine",
    "fitted": "forecaster.fitted",
    "paths": "forecaster.paths",
    "utils": "base",
    "models.training": "models.neural.training",
    "models.estimators": "models.tabular.estimators",
}
CLASSES = {
    "_Custom": "CustomTransform",
    "_Model": "ModelDetector",
    "_Positive": "PositiveRegressor",
    "_Probability": "ProbabilityRegressor",
    "_Module": "ForecastModule",
    "_Shape": "NetworkShape",
}


def class_path(module: str, name: str) -> tuple[str, str]:
    """Resolve the serialized name of a zukunft object before importing it."""
    path = module.removeprefix("zukunft.")
    if path.startswith(("models.neural._networks.", "models.neural.networks.")):
        # Keep the trained layers until FittedNetwork rebuilds the old encoder.
        return "torch.nn", "Module"
    if name in ("_Positive", "_Probability"):
        path = "models.combined.hurdle"
    elif path == "models.tabular" and name in ("_Fitted", "_EstimatorSet"):
        path = "models.tabular.fitted"
    elif path == "models.pretrained" and name == "_Fitted":
        path = "models.pretrained.base"
    elif name == "_LightGBMPoint":
        path = "models.tabular.lightgbm"
    elif name == "_Module":
        path = "models.neural.module"
    elif path.startswith("transforms._"):
        path = "transforms"
    if name == "_Fitted":
        name = "FittedPretrained" if "pretrained" in path else "FittedTabular"
    path = path.removeprefix("_").replace("._", ".")
    return f"zukunft.{MODULES.get(path, path)}", CLASSES.get(name, name.removeprefix("_"))


def legacy_metric(state: dict[str, Any]) -> Any:
    """Recover the formula and display name of a score saved in format 1."""
    from .. import metrics

    # Old scores stored the actual expression, even after a user renamed it.
    # Match that expression so a custom score can still use a built-in name.
    candidates = []
    if state["season"] is not None:
        candidates.extend((metrics.mase(state["season"]), metrics.rmsse(state["season"])))
    if state["vs"] is not None:
        candidates.append(metrics.skill(state["vs"]))
    for metric in candidates:
        if state["expr"].meta.undo_aliases().meta.eq(metric.expr.meta.undo_aliases()):
            return metric.replace(name=state["name"], lower_is_better=state["lower_is_better"])
    return metrics.Metric(**state)


def legacy_spec(module: str, base: type) -> type:
    """Reconstruct a typed specification from a format 1 state dictionary."""
    from ..metrics import Metric

    # Format 1 recorded the family namespace. Its variants may now live in
    # separate files, so look them up through the original import path.
    variants = {
        cls.kind: cls
        for cls in vars(sys.modules[module]).values()
        if isinstance(cls, type) and issubclass(cls, base) and "kind" in vars(cls)
    }

    def restore_state(instance: object, state: dict[str, Any]) -> None:
        if base is Metric:
            current = legacy_metric(state)
        else:
            cls = variants.get(state["kind"])
            if cls is None:
                raise ValueError(f"Unknown saved {base.__name__} kind {state['kind']!r}")
            current = cls(**{f.name: state[f.name] for f in fields(cls) if f.init})
        # The unpickler already holds references to this instance. Replace
        # its type in place before the enclosing Forecaster validates it.
        instance.__class__ = type(current)
        vars(instance).update(vars(current))

    # Match the family's parent (object or ABC) so the in-place class change
    # has a compatible layout without inheriting abstract methods.
    return type("LegacySpec", base.__bases__, {"__setstate__": restore_state})
