"""Identify the StatsForecast wheel and SLSQP generation used for volatility fits."""

import platform

import numpy as np
import scipy


def fixture_name() -> str:
    """Return the exact host-specific reference name, even if it is missing."""
    arch = platform.machine().lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(arch, arch)
    target = f"{platform.system().lower()}_{arch}"
    # Keep the original Apple Silicon fixtures at their published paths.
    suffix = "" if target == "darwin_aarch64" else f"_{target}"
    # SciPy 1.16 replaced the Fortran implementation of SLSQP.
    if np.lib.NumpyVersion(scipy.__version__) < "1.16.0":
        suffix += "_legacy"
    return f"volatility{suffix}.parquet"
