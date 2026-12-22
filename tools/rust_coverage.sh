#!/usr/bin/env bash
# Requires cargo-llvm-cov, rustup component llvm-tools-preview and the dev environment.
# Include plug-in expressions, which Polars calls through the shared library.
set -euo pipefail

cd "$(dirname "$0")/.."
case "$(uname -s)" in
    Darwin) library=lib_kernels.dylib ;;
    Linux) library=lib_kernels.so ;;
    *) echo "Use Linux or macOS to collect plug-in coverage" >&2; exit 1 ;;
esac
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}/llvm-cov-target"
coverage_env=$(cargo llvm-cov show-env --sh)
eval "$coverage_env"
cargo llvm-cov clean --workspace
# The plugin's exported entry points need a Polars runtime. Build them as
# a shared library once to avoid a second set of symbols in an empty test binary.
cargo test --package zukunft-core --locked
cargo build --package zukunft-plugin --locked

coverage_package=$(mktemp -d)
trap 'rm -rf -- "$coverage_package"' EXIT
export PYTHONPATH="$coverage_package"
# Keep the checkout from taking precedence over the instrumented package.
export PYTHONSAFEPATH=1
cp -R zukunft "$PYTHONPATH/"
plugin="$CARGO_TARGET_DIR/debug/$library"
cp "$plugin" "$PYTHONPATH/zukunft/_kernels.abi3.so"
python - <<'PY'
import os
from pathlib import Path

from zukunft import _kernels

assert Path(_kernels.__file__).is_relative_to(Path(os.environ["PYTHONPATH"]))
assert _kernels.smoothing([2, 4, 6], 0.5) == 4.5
PY
PYTHONPATH="$coverage_package:$PWD" python -m pytest --override-ini pythonpath= -q \
    tests/unit/test_statistical.py tests/integration/test_statistical_paths.py \
    tests/reference/test_statistical*.py tests/unit/test_stages.py \
    tests/reference/test_tbats.py tests/reference/test_volatility.py \
    tests/unit/test_ts.py tests/reference/test_ts_reference.py
cargo llvm-cov report --summary-only --object "$plugin" --fail-under-lines 90
