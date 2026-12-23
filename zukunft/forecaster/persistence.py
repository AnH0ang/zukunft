"""Version-checked storage for trusted model artifacts."""

from __future__ import annotations

import json
import pickle
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import quote

import numpy as np
import polars as pl

from zukunft.models.serialization import (
    BoosterReference,
    NetworkReference,
    load_native,
    save_booster,
    save_network,
)

if TYPE_CHECKING:
    from .fitted import Fitted

type Reference = BoosterReference | NetworkReference

_FORMAT = "2"


def version_stamp() -> dict[str, str]:
    """Record the runtime and package versions used to write the snapshot."""
    import scipy

    from zukunft import __version__

    versions = {
        "format": _FORMAT,
        "zukunft": __version__,
        "polars": pl.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
    }
    for library in (
        "lightgbm",
        "catboost",
        "xgboost",
        "sklearn",
        "torch",
        "lightning",
        "statsmodels",
        "sktime",
    ):
        if library in sys.modules:
            versions[library] = version("scikit-learn" if library == "sklearn" else library)
    return versions


def save(fitted: Fitted, path: Path) -> None:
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


def write_snapshot(fitted: Fitted, path: Path) -> None:
    """Write fitted values, model payloads and references into a staging directory."""
    (path / "state").mkdir()
    (path / "data").mkdir()
    refs: dict[int, Reference] = {}
    for name, value in fitted.state.items():
        relative = Path("state", f"{quote(name, safe='')}.parquet")
        value.write_parquet(path / relative)
        refs[id(value)] = ("parquet", relative.as_posix())

    class Writer(pickle.Pickler):
        directory = Path("models")

        def persistent_id(self, obj: object) -> Reference | None:
            if id(obj) in refs:
                return refs[id(obj)]
            if isinstance(obj, pl.LazyFrame):
                relative = Path("data", f"{len(refs)}.parquet")
                obj.sink_parquet(path / relative)
                refs[id(obj)] = ("scan", relative.as_posix())
            elif ref := save_booster(obj, path, self.directory, len(refs)):
                refs[id(obj)] = ref
            return refs.get(id(obj))

    for name, fits in fitted._fits.items():
        for i, fit in enumerate(fits):
            payload = fit.data
            if id(payload) in refs:
                continue
            relative = Path(
                "models",
                quote(name, safe="") if name not in (".", "..") else f"_{name}",
                f"{i}.bin",
            )
            (path / relative).parent.mkdir(exist_ok=True, parents=True)
            if saved := save_network(payload, path, relative):
                network_id, ref = saved
                refs[network_id] = ref
            with (path / relative).open("wb") as file:
                writer = Writer(file, protocol=5)
                writer.directory = relative.parent
                writer.dump(payload)
            refs[id(payload)] = ("pickle", relative.as_posix())

    with (path / "spec.bin").open("wb") as file:
        Writer(file, protocol=5).dump(fitted)
    (path / "versions.json").write_text(json.dumps(version_stamp(), indent=2) + "\n")


def restore(path: Path) -> Fitted:
    """Check the snapshot version and resolve its saved data and model references."""
    stamp = json.loads((path / "versions.json").read_text())
    for key, installed in version_stamp().items():
        if key in ("polars", "zukunft") and stamp.get(key) != installed:
            raise ValueError(f"load needs {key}=={stamp.get(key)}. Installed {installed}")
    saved_format = stamp.get("format")
    if saved_format != _FORMAT:
        raise ValueError(f"Unknown saved model format {saved_format!r}")
    cache: dict[str, object] = {}

    class Reader(pickle.Unpickler):
        def persistent_load(self, ref: Reference) -> object:
            kind, relative = ref[:2]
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
                    cache[relative] = load_native(kind, file, ref[2:])
            return cache[relative]

    with (path / "spec.bin").open("rb") as file:
        return Reader(file).load()
