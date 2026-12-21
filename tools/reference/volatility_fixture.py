"""Identify the StatsForecast wheel and SLSQP generation used for volatility fits."""

import platform
from pathlib import Path

import numpy as np
import scipy.linalg
import threadpoolctl


def _scipy_blas_core() -> str:
    """Identify the OpenBLAS kernel loaded by scipy.linalg from the Linux wheel."""
    for lib in threadpoolctl.threadpool_info():
        if Path(lib["filepath"]).parent.name == "scipy.libs" and lib.get("architecture"):
            return lib["architecture"].lower()
    return "generic"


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
    elif target == "linux_x86_64":
        # Modern SLSQP calls BLAS. The reduction order changes subsequent
        # finite differences and can send constrained fits to different optima.
        suffix += f"_{_scipy_blas_core()}"
    return f"volatility{suffix}.parquet"
