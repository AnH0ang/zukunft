"""Version-checked storage for trusted model artifacts."""

from __future__ import annotations

import json
import pickle
import platform
import sys
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

import numpy as np
import polars as pl
import scipy

_FORMAT = "2"


def _stamp() -> dict[str, str]:
    from . import __version__

    versions = {
        "format": _FORMAT,
        "zukunft": __version__,
        "polars": pl.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
    }
    for library in ("lightgbm", "catboost", "xgboost", "sklearn", "torch", "lightning"):
        if library in sys.modules:
            versions[library] = version("scikit-learn" if library == "sklearn" else library)
    return versions


def save(fitted: Any, path: Path) -> None:
    # A model loaded from this same directory can still have outstanding scans.
    # Materialize all of them before replacing any of their source files.
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as staging:
        root = Path(staging)
        _write(fitted, root)
        for directory in ("data", "state", "models"):
            for file in (root / directory).rglob("*"):
                if file.is_file():
                    dest = path / file.relative_to(root)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    file.replace(dest)
        for name in ("spec.bin", "versions.json"):
            (root / name).replace(path / name)


def _write(fitted: Any, path: Path) -> None:
    (path / "state").mkdir()
    (path / "data").mkdir()
    refs: dict[int, tuple] = {}
    for name, value in fitted.state.items():
        relative = Path("state", f"{quote(name, safe='')}.parquet")
        value.write_parquet(path / relative)
        refs[id(value)] = ("parquet", relative.as_posix())

    class Writer(pickle.Pickler):
        directory = Path("models")

        def persistent_id(self, obj: Any) -> Any:
            if id(obj) in refs:
                return refs[id(obj)]
            if isinstance(obj, pl.LazyFrame):
                relative = Path("data", f"{len(refs)}.parquet")
                obj.sink_parquet(path / relative)
                refs[id(obj)] = ("scan", relative.as_posix())
            elif type(obj).__name__ == "Booster" and type(obj).__module__.startswith(
                ("lightgbm.", "xgboost.")
            ):
                lib = type(obj).__module__.split(".")[0]
                ext = "txt" if lib == "lightgbm" else "ubj"
                relative = self.directory / f"{len(refs)}.{ext}"
                (path / relative).parent.mkdir(exist_ok=True, parents=True)
                obj.save_model(str(path / relative))
                refs[id(obj)] = (lib, relative.as_posix())
            elif (
                type(obj).__module__ == "catboost.core"
                and type(obj).__name__ in ("CatBoostRegressor", "CatBoostClassifier")
                and obj.is_fitted()
            ):
                relative = self.directory / f"{len(refs)}.cbm"
                (path / relative).parent.mkdir(exist_ok=True, parents=True)
                obj.save_model(str(path / relative))
                refs[id(obj)] = ("catboost", relative.as_posix(), type(obj).__name__)
            return refs.get(id(obj))

    for name, leaves in fitted._leaves.items():
        for i, leaf in enumerate(leaves):
            payload = leaf.data
            if id(payload) in refs:
                continue
            relative = Path(
                "models",
                quote(name, safe="") if name not in (".", "..") else f"_{name}",
                f"{i}.bin",
            )
            (path / relative).parent.mkdir(exist_ok=True, parents=True)
            if (
                type(payload).__module__ == "zukunft.models.neural._training"
                and type(payload).__name__ == "FittedNetwork"
            ):
                import torch

                network = payload.network
                weights = relative.with_suffix(".pt")
                torch.save(network.state_dict(), path / weights)
                channels = len(payload.ids) if network.spec.multivariate else 1
                refs[id(network)] = (
                    "torch",
                    weights.as_posix(),
                    network.spec,
                    payload.c,
                    payload.h,
                    channels,
                    network.role_sizes,
                    network.limits,
                )
            with (path / relative).open("wb") as file:
                writer = Writer(file, protocol=5)
                writer.directory = relative.parent
                writer.dump(payload)
            refs[id(payload)] = ("pickle", relative.as_posix())

    with (path / "spec.bin").open("wb") as file:
        Writer(file, protocol=5).dump(fitted)
    (path / "versions.json").write_text(json.dumps(_stamp(), indent=2) + "\n")


def _native(kind: str, file: Path, config: list[Any]) -> Any:
    if kind == "lightgbm":
        import lightgbm

        return lightgbm.Booster(model_file=str(file))
    if kind == "xgboost":
        import xgboost

        return xgboost.Booster(model_file=str(file))
    if kind == "catboost":
        import catboost

        return getattr(catboost, config[0])().load_model(str(file))
    if kind == "torch":
        import torch

        from .models.neural._training import _Module

        weights = torch.load(file, map_location="cpu", weights_only=True)
        with torch.random.fork_rng(devices=[]):
            spec, context, horizon, series, roles, limits = config
            network = _Module(
                spec, context, horizon, series, sum(roles), tuple(weights["levels"].tolist()), roles
            )
            network.limits = limits
        network.load_state_dict(weights)
        return network.eval()
    raise ValueError(f"Unknown saved model format {kind!r}")


def _legacy_metric(state: dict[str, Any]) -> Any:
    from . import metrics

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


def _legacy_spec(base: type) -> type:
    from .metrics import Metric

    # Format 1 stored one class per family. Read the tags from the new concrete
    # classes, including variants that inherit through an intermediate class.
    variants = {
        cls.kind: cls
        for cls in vars(sys.modules[base.__module__]).values()
        if isinstance(cls, type) and issubclass(cls, base) and "kind" in vars(cls)
    }

    class LegacySpec:
        def __setstate__(self, state: dict[str, Any]) -> None:
            if base is Metric:
                current = _legacy_metric(state)
            else:
                cls = variants.get(state["kind"])
                if cls is None:
                    raise ValueError(f"Unknown saved {base.__name__} kind {state['kind']!r}")
                current = cls(**{f.name: state[f.name] for f in fields(cls) if f.init})
            # The unpickler already holds references to this instance. Replace
            # its type in place before the enclosing Forecaster validates it.
            self.__class__ = type(current)
            vars(self).update(vars(current))

    return LegacySpec


def restore(path: Path) -> Any:
    stamp = json.loads((path / "versions.json").read_text())
    for key, installed in _stamp().items():
        if key in ("polars", "zukunft") and stamp.get(key) != installed:
            raise ValueError(f"load needs {key}=={stamp.get(key)}. Installed {installed}")
    legacy = "format" not in stamp
    if not legacy and stamp["format"] != _FORMAT:
        raise ValueError(f"Unknown saved model format {stamp['format']!r}")
    cache: dict[str, Any] = {}

    class Reader(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if legacy:
                if module == "zukunft._engine" and name in ("_Positive", "_Probability"):
                    module = "zukunft.models.combined"
                if (module, name) in {
                    ("zukunft.adjustments", "Adjustment"),
                    ("zukunft.features", "Scope"),
                    ("zukunft.metrics", "Metric"),
                    ("zukunft.outliers", "Detector"),
                    ("zukunft.preprocessing", "Stage"),
                    ("zukunft.transforms", "Stage"),
                    ("zukunft.uncertainty", "Uncertainty"),
                }:
                    return _legacy_spec(super().find_class(module, name))
            return super().find_class(module, name)

        def persistent_load(self, ref: tuple) -> Any:
            kind, relative, *config = ref
            if relative not in cache:
                file = path / relative
                if kind == "scan":
                    cache[relative] = pl.scan_parquet(file)
                elif kind == "parquet":
                    cache[relative] = pl.read_parquet(file)
                elif kind == "pickle":
                    with file.open("rb") as source:
                        cache[relative] = Reader(source).load()
                else:
                    cache[relative] = _native(kind, file, config)
            return cache[relative]

    with (path / "spec.bin").open("rb") as file:
        return Reader(file).load()
