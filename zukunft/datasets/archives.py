"""Verify source archives and cache the extracted series as Parquet."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable, Collection
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import polars as pl

from .sources import SOURCES

Cache = Path | str | None


def lookup_dataset(name: str, groups: Collection[str]) -> str:
    """Resolve the group name to its spelling in the archive."""
    for key in groups:
        if name.lower() == key.lower():
            return key
    raise ValueError(f"Unknown group {name!r}. Choose from {list(groups)}.")


def verify_checksum(path: Path, digest: str) -> None:
    """Check that the archive matches its published SHA-256 digest."""
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(
                f"Dataset checksum mismatch for {path.name}. "
                "Check the source and remove the corrupt archive."
            )


def read_archive(name: str, root: Path) -> Path:
    """Return a verified archive, downloading it only on a cache miss."""
    url, digest = SOURCES[name]
    archive = root / f"{name}.zip"
    if archive.exists():
        verify_checksum(archive, digest)
        return archive

    temp = tempfile.NamedTemporaryFile(dir=root, delete=False)
    try:
        with temp, urlopen(url, timeout=120) as response:
            shutil.copyfileobj(response, temp)
        verify_checksum(Path(temp.name), digest)
        os.replace(temp.name, archive)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return archive


def cached_file(
    name: str, cache_dir: Cache, read: Callable[[ZipFile], pl.DataFrame], suffix: str = ""
) -> pl.LazyFrame:
    """Scan a Parquet cache keyed by dataset, group and source checksum."""
    if name not in SOURCES:
        raise ValueError(f"Unknown dataset {name!r}. Check datasets.catalog().")
    if suffix and not suffix.replace("_", "").isalnum():
        raise ValueError("Invalid dataset group.")
    root = Path(cache_dir or os.environ.get("ZUKUNFT_CACHE", Path.home() / ".cache" / "zukunft"))
    root.mkdir(exist_ok=True, parents=True)
    path = root / f"{name}{suffix}-{SOURCES[name][1][:10]}.parquet"
    if not path.exists():
        with ZipFile(read_archive(name, root)) as z:
            frame = read(z)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            frame.write_parquet(temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return pl.scan_parquet(path)
