"""Version-checked storage for trusted model artifacts."""

from __future__ import annotations

import json
import pickle
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

import numpy as np
import polars as pl
import scipy

from .legacy import class_path, legacy_spec

_FORMAT = "2"


def version_stamp() -> dict[str, str]:
    """Record the runtime and package versions used to write the snapshot."""
    from .. import __version__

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
    """Stage a complete snapshot before replacing any existing files."""
    # A model loaded from this same directory can still have outstanding scans.
    # Materialize all of them before replacing any of their source files.
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as staging:
        root = Path(staging)
        write_snapshot(fitted, root)
        for directory in ("data", "state", "models"):
            for file in (root / directory).rglob("*"):
                if file.is_file():
                    dest = path / file.relative_to(root)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    file.replace(dest)
        for name in ("spec.bin", "versions.json"):
            (root / name).replace(path / name)


def write_snapshot(fitted: Any, path: Path) -> None:
    """Write fitted values, model payloads and references into a staging directory."""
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
                type(payload).__module__ == "zukunft.models.neural.training"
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
    (path / "versions.json").write_text(json.dumps(version_stamp(), indent=2) + "\n")


def load_native(kind: str, file: Path, config: list[Any]) -> Any:
    """Restore a model from its library’s native file format."""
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

        from ..models.neural.module import ForecastModule

        weights = torch.load(file, map_location="cpu", weights_only=True)
        return ForecastModule.from_weights(*config, weights=weights)
    raise ValueError(f"Unknown saved model format {kind!r}")


def restore(path: Path) -> Any:
    """Check the snapshot version and resolve its saved data and model references."""
    stamp = json.loads((path / "versions.json").read_text())
    for key, installed in version_stamp().items():
        if key in ("polars", "zukunft") and stamp.get(key) != installed:
            raise ValueError(f"load needs {key}=={stamp.get(key)}. Installed {installed}")
    legacy = "format" not in stamp
    if not legacy and stamp["format"] != _FORMAT:
        raise ValueError(f"Unknown saved model format {stamp['format']!r}")
    cache: dict[str, Any] = {}

    class Reader(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module.startswith("zukunft."):
                module, name = class_path(module, name)
            cls = super().find_class(module, name)
            if legacy and (module, name) in {
                ("zukunft.adjustments", "Adjustment"),
                ("zukunft.features", "Scope"),
                ("zukunft.metrics", "Metric"),
                ("zukunft.outliers", "Detector"),
                ("zukunft.preprocessing", "Stage"),
                ("zukunft.transforms", "Stage"),
                ("zukunft.uncertainty", "Uncertainty"),
            }:
                return legacy_spec(module, cls)
            return cls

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
                    cache[relative] = load_native(kind, file, config)
            return cache[relative]

    with (path / "spec.bin").open("rb") as file:
        return Reader(file).load()
