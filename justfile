set dotenv-load
set positional-arguments
set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

export PATH := justfile_directory() + "/.venv/bin:" + env("PATH")
export PYTHONPATH := justfile_directory()

examples := "--doctest-modules zukunft --codeblocks docs/technical"

# List available recipes
[private]
default:
    @just --list --unsorted

# --- deps ---------------------------------------------------------------

# Install the editable package with all extras and dependency groups
[group('deps')]
setup: (install "--extras" "gbm,torch,tune,plots,holidays,chronos,timesfm" "--group" "docs,reference")

# Install in development mode with Maturin, e.g. just install --extras gbm,tune
[group('deps')]
install *args:
    @test -x .venv/bin/python || uv venv .venv
    # Maturin selects the dependencies. Its uv backend reads the locked versions.
    @uv export --locked --all-extras --all-groups --no-emit-project --no-hashes > .venv/constraints.txt
    VIRTUAL_ENV="$PWD/.venv" UV_CONSTRAINT=.venv/constraints.txt \
        uvx --isolated maturin develop --uv --locked --group dev "$@"

# Update both lockfiles and reinstall the development package
[group('deps')]
upgrade: && install
    cargo update
    uv lock --upgrade

# --- build --------------------------------------------------------------

# Rebuild the Rust extension in the development environment
[group('build')]
build: install

# Build a release wheel and source distribution
[group('build')]
wheel:
    maturin build --release --locked --sdist

# --- lint ---------------------------------------------------------------

# Apply Ruff fixes and format Python and Rust
[group('lint')]
format:
    ruff check --fix
    ruff format
    cargo fmt --all

# Check formatting, lint rules, types, imports and package metadata
[group('lint')]
lint:
    ruff check
    ruff format --check
    validate-pyproject pyproject.toml
    lint-imports
    pyrefly check
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets --locked -- -D warnings

# Run all lint checks and tests
[group('lint')]
check: lint test

# --- test ---------------------------------------------------------------

# A checkout can move the Python package without moving its compiled plugin.
[private]
ensure-kernels:
    @compgen -G 'zukunft/_kernels*.so' >/dev/null || \
        compgen -G 'zukunft/_kernels*.pyd' >/dev/null || \
        just install

# Run the Rust and Python test suites
[group('test')]
test: test-rust test-python

# Run Rust workspace tests with optional cargo test arguments
[group('test')]
test-rust *args:
    cargo test --workspace --locked "$@"

# Run Python tests with optional pytest arguments
[group('test')]
test-python *args: ensure-kernels
    python -m pytest -q "$@"

# Show uncovered Python lines
[group('test')]
coverage *args: ensure-kernels
    python -m pytest --cov=zukunft --cov-report=term-missing "$@"

# Check Rust coverage across unit tests and Python plugin calls
[group('test')]
rust-coverage:
    bash tools/rust_coverage.sh

# --- docs ---------------------------------------------------------------

# Test examples and build the documentation
[group('docs')]
docs: docs-test docs-build

# Test examples in docstrings and Markdown
[group('docs')]
docs-test *args: ensure-kernels
    python -m pytest -q {{ examples }} "$@"

# Build the docs in strict mode and generate the benchmark report
[group('docs')]
docs-build:
    zensical build --clean --strict
    asv publish

# Serve the documentation locally
[group('docs')]
docs-serve *args:
    zensical serve "$@"

# --- benchmarks ---------------------------------------------------------

# Run benchmarks once without saving results
[group('benchmarks')]
bench *args:
    asv run --quick --dry-run "$@"

# --- release ------------------------------------------------------------

# Check release readiness with optional extra Python coverage files
[group('release')]
release-check *reports: lint test-rust && rust-coverage docs-build wheel
    python -m pytest -q tests {{ examples }} --cov=zukunft --cov-report=
    if (( $# )); then coverage combine --append --keep "$@"; fi
    coverage report --show-missing --fail-under=100
