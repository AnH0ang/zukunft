set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
export PATH := justfile_directory() + "/.venv/bin:" + env_var("PATH")
export PYTHONPATH := justfile_directory() + "/src"

examples := "--doctest-modules src/zukunft --codeblocks docs/technical"

default:
    @just --list

setup:
    uv sync --locked

build:
    maturin develop --locked

wheel:
    maturin build --release --locked --sdist

format:
    ruff check --fix
    ruff format
    cargo fmt --all

lint:
    ruff check
    ruff format --check
    validate-pyproject pyproject.toml
    lint-imports
    pyrefly check
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets --locked -- -D warnings

_rust-test:
    cargo test --workspace --locked

test: _rust-test
    python -m pytest -q

check: lint test

coverage:
    python -m pytest --cov=zukunft --cov-report=term-missing

docs: && _site
    python -m pytest -q {{examples}}

_site:
    zensical build --clean --strict
    asv publish

bench:
    asv run --quick --dry-run

rust-coverage:
    bash tools/rust_coverage.sh

release-check *reports: lint _rust-test && rust-coverage _site wheel
    python -m pytest -q tests {{examples}} --cov=zukunft --cov-report=
    if [[ -n "{{reports}}" ]]; then coverage combine --append --keep {{reports}}; fi
    coverage report --show-missing --fail-under=100
