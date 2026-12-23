set quiet
set positional-arguments

alias fmt := format
alias check := lint
alias setup := sync
alias bench := benchmark

[private]
default:
    just --list --unsorted

[doc("Build the extension in debug mode")]
[group("Build")]
build:
    uv run --locked --only-dev maturin develop --uv --locked

[doc("Build the extension in release mode")]
[group("Build")]
build-release:
    uv run --locked --only-dev maturin develop --uv --locked --release

[doc("Clean then perform a release build")]
[group("Build")]
rebuild: clean build-release

[doc("Remove build artefacts")]
[group("Build")]
clean:
    rm -rf build/ dist/ *.egg-info target/

[doc("Install all extras and development groups from the lockfile")]
[group("Dev")]
sync:
    RUST_LOG=warn,uv_build_frontend=debug uv sync --all-extras --all-groups --locked

[doc("Update both lockfiles and sync the environment")]
[group("Dev")]
upgrade: && sync
    cargo update
    uv lock --upgrade

[doc("Format Python and sort imports, plus Rust for the full project")]
[group("Dev")]
format *path=".":
    uv run --no-sync ruff format "$@"
    uv run --no-sync ruff check --fix --unsafe-fixes --select I "$@"
    if [ "$1" = . ]; then cargo fmt --all; fi

[doc("Lint Python without autofix")]
[group("Dev")]
lint *args=".":
    uv run --no-sync ruff check "$@"

[doc("Type-check zukunft with Pyrefly")]
[group("Dev")]
typecheck *args="zukunft":
    uv run --no-sync pyrefly check "$@"

[doc("Check lint, types, formatting, imports, metadata and Rust")]
[group("Dev")]
verify: lint typecheck
    uv run --no-sync ruff format --check
    uv run --no-sync validate-pyproject pyproject.toml
    PYTHONPATH=. uv run --no-sync lint-imports
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets --locked -- -D warnings

[doc("Run Rust and Python tests, forwarding arguments to pytest")]
[group("Test")]
test *args: test-rust
    just test-python "$@"

[doc("Run the Rust workspace tests")]
[group("Test")]
test-rust *args:
    cargo test --workspace --locked "$@"

[doc("Run the Python suite without benchmarks")]
[group("Test")]
test-python *args:
    uv run --no-sync pytest -vv --show-capture=no --tb=line "$@"

[doc("Benchmark zukunft tasks")]
[group("Test")]
benchmark *args:
    just _benchmark tests/benchmarks/tasks "$@"

[doc("Compare zukunft with other forecasting libraries")]
[group("Test")]
benchmark-comparisons *args:
    just _benchmark tests/benchmarks/comparisons "$@"

_benchmark +args:
    # Set limits before pytest plugins initialize worker pools.
    PYTHONHASHSEED=82 POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    uv run --no-sync pytest -m benchmark \
        --benchmark-name=short --benchmark-group-by=group,param \
        --benchmark-warmup=on --benchmark-warmup-iterations=5 \
        --benchmark-disable-gc --benchmark-min-rounds=5 --benchmark-min-time=0.005 \
        --benchmark-sort=name --benchmark-columns=median,iqr,mean,stddev,min,max,rounds,iterations "$@"

[doc("Show uncovered Python lines")]
[group("Test")]
coverage *args:
    uv run --no-sync pytest --cov=zukunft --cov-report=term-missing "$@"

[doc("Test examples and build the documentation")]
[group("Docs")]
docs: docs-test docs-build

[doc("Test the README and documentation examples")]
[group("Docs")]
docs-test *args:
    uv run --no-sync pytest -q --codeblocks README.md docs "$@"
    uv run --no-sync jupyter nbconvert --execute --to notebook --stdout \
        docs/getting-started/first-forecast.ipynb \
        docs/tutorials/statistical.ipynb docs/tutorials/pretrained.ipynb \
        docs/how-to/availability.ipynb docs/how-to/datasets.ipynb docs/how-to/detectors.ipynb \
        docs/how-to/diagnostics.ipynb docs/how-to/model.ipynb > /dev/null

[doc("Run all or selected documentation notebooks and save their outputs in place")]
[group("Docs")]
docs-notebooks *paths="docs/**/*.ipynb":
    POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --no-sync jupyter nbconvert --execute --inplace \
        --NbConvertApp.recursive_glob=True --ExecutePreprocessor.record_timing=False "$@"

[doc("Build the documentation")]
[group("Docs")]
docs-build:
    uv run --no-sync zensical build --clean --strict

[doc("Serve the documentation locally")]
[group("Docs")]
docs-serve *args:
    uv run --no-sync zensical serve "$@"

[arg("part", pattern="major|minor|patch")]
[doc("Bump the package version and refresh Cargo.lock")]
[group("Release")]
bump part:
    uvx bump-my-version@1.8.8 bump "$1"
    cargo update --workspace

[doc("Build a release wheel and source distribution in dist/")]
[group("Release")]
wheel:
    uv run --no-sync maturin build --release --locked --sdist --out dist

[doc("Dry-run publishing the staged distributions to PyPI")]
[group("Release")]
publish-dry-run:
    UV_PUBLISH_TOKEN=${UV_PUBLISH_TOKEN:-""} uv publish --dry-run

[doc("Check release readiness with optional extra Python coverage files")]
[group("Release")]
release-check *reports: verify test-rust && docs-build wheel
    uv run --no-sync pytest -q tests --codeblocks README.md docs --cov=zukunft --cov-report=
    if [ "$#" -gt 0 ]; then uv run --no-sync coverage combine --append --keep "$@"; fi
    uv run --no-sync coverage report --show-missing --fail-under=100
