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

# Install all locked dependencies, including every extra and dependency group
[group('deps')]
setup: (install "--all-extras" "--all-groups")

# Install locked dependencies with uv options, e.g. just install --extra gbm
[group('deps')]
install *args:
    uv sync --locked "$@"

# Update both lockfiles and sync the Python environment
[group('deps')]
upgrade:
    cargo update
    uv sync --upgrade

# --- build --------------------------------------------------------------

# Rebuild the Rust extension in the development environment
[group('build')]
build:
    maturin develop --locked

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
        uv sync --locked --inexact --reinstall-package zukunft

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
