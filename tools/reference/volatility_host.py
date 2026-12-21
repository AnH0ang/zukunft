"""Generate platform-native volatility fixtures without installing StatsForecast in core."""

import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

if __package__:
    from .volatility_fixture import fixture_name
else:
    from volatility_fixture import fixture_name


def main() -> None:
    if (Path(__file__).resolve().parents[2] / "tests/reference/data" / fixture_name()).exists():
        return
    dependencies = [
        f"{name}=={version(name)}" for name in ("numpy", "scipy", "polars", "threadpoolctl")
    ]
    # StatsForecast 2.1.1 does not provide a CPython 3.15 wheel. Use the same
    # native solver and libraries under the supported Python 3.13 interpreter.
    py = f"3.{sys.version_info.minor}" if sys.version_info.minor <= 14 else "3.13"
    command = ["uv", "run", "--isolated", "--no-project", "--python", py]
    for requirement in [*dependencies, "statsforecast==2.1.1"]:
        command.extend(["--with", requirement])
    command.extend(["python", str(Path(__file__).with_name("volatility.py"))])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
