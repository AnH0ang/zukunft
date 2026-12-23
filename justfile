set quiet := true
set positional-arguments

alias fmt := format
alias check := lint
alias setup := sync
alias bench := benchmark

[private]
default:
    just --list --unsorted

[group("Build")]
[doc("Build the extension in debug mode")]
build:
    uv run --locked --only-dev maturin develop --uv --locked

[group("Build")]
[doc("Build the extension in release mode")]
build-release:
    uv run --locked --only-dev maturin develop --uv --locked --release

[group("Build")]
[doc("Clean then perform a release build")]
rebuild: clean build-release

[group("Build")]
[doc("Remove build artefacts")]
clean:
    rm -rf build/ dist/ *.egg-info target/

[group("Dev")]
[doc("Install all extras and development groups from the lockfile")]
sync:
    uv sync --all-extras --all-groups --locked

[group("Dev")]
[doc("Update both lockfiles and sync the environment")]
upgrade: && sync
    cargo update
    uv lock --upgrade

[group("Dev")]
[doc("Format Python and sort imports, plus Rust for the full project")]
format *path=".":
    uv run --no-sync ruff format "$@"
    uv run --no-sync ruff check --fix --unsafe-fixes --select I "$@"
    if [ "$1" = . ]; then cargo fmt --all; fi

[group("Dev")]
[doc("Lint Python without autofix")]
lint *args=".":
    uv run --no-sync ruff check "$@"

[group("Dev")]
[doc("Type-check zukunft with Pyrefly")]
typecheck *args="zukunft":
    uv run --no-sync pyrefly check "$@"

[group("Dev")]
[doc("Check lint, types, formatting, imports, metadata and Rust")]
verify: lint typecheck
    uv run --no-sync ruff format --check
    uv run --no-sync validate-pyproject pyproject.toml
    PYTHONPATH=. uv run --no-sync lint-imports
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets --locked -- -D warnings

[group("Test")]
[doc("Run Rust and Python tests, forwarding arguments to pytest")]
test *args: test-rust
    just test-python "$@"

[group("Test")]
[doc("Run the Rust workspace tests")]
test-rust *args:
    cargo test --workspace --locked "$@"

[group("Test")]
[doc("Run the Python suite without benchmarks")]
test-python *args:
    uv run --no-sync pytest -vv --show-capture=no --tb=line "$@"

[group("Test")]
[doc("Run benchmarks, optionally selecting -k tasks or -k comparisons")]
benchmark *args:
    # Set limits before pytest plugins import NumPy and initialize BLAS.
    POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    uv run --no-sync pytest tests/benchmarks -m benchmark \
        --benchmark-name=short --benchmark-group-by=group,param \
        --benchmark-min-rounds=3 --benchmark-sort=name \
        --benchmark-columns=min,max,mean,median,stddev,rounds,iterations "$@"

[group("Test")]
[doc("Show uncovered Python lines")]
coverage *args:
    uv run --no-sync pytest --cov=zukunft --cov-report=term-missing "$@"

[group("Docs")]
[doc("Test examples and build the documentation")]
docs: docs-test docs-build

[group("Docs")]
[doc("Test Python examples in the technical documentation")]
docs-test *args:
    uv run --no-sync pytest -q --codeblocks docs/technical "$@"

[group("Docs")]
[doc("Run all or selected documentation notebooks and save their outputs in place")]
docs-notebooks *paths="docs/**/*.ipynb":
    POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --no-sync jupyter nbconvert --execute --inplace \
        --NbConvertApp.recursive_glob=True --ExecutePreprocessor.record_timing=False "$@"

[group("Docs")]
[doc("Build the documentation")]
docs-build:
    uv run --no-sync zensical build --clean --strict

[group("Docs")]
[doc("Serve the documentation locally")]
docs-serve *args:
    uv run --no-sync zensical serve "$@"

[group("Release")]
[doc("Bump the package version and refresh Cargo.lock")]
[arg("part", pattern="major|minor|patch")]
bump part:
    uvx bump-my-version@1.8.8 bump "$1"
    cargo update --workspace

[group("Release")]
[doc("Build a release wheel and source distribution in dist/")]
wheel:
    uv run --no-sync maturin build --release --locked --sdist --out dist

[group("Release")]
[doc("Dry-run publishing the staged distributions to PyPI")]
publish-dry-run:
    UV_PUBLISH_TOKEN=${UV_PUBLISH_TOKEN:-""} uv publish --dry-run

[group("Release")]
[doc("Check release readiness with optional extra Python coverage files")]
release-check *reports: verify test-rust && docs-build wheel
    uv run --no-sync pytest -q tests --codeblocks docs/technical --cov=zukunft --cov-report=
    if [ "$#" -gt 0 ]; then uv run --no-sync coverage combine --append --keep "$@"; fi
    uv run --no-sync coverage report --show-missing --fail-under=100
