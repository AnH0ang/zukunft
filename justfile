set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
export PATH := justfile_directory() + "/.venv/bin:" + env_var("PATH")
export PYTHONPATH := justfile_directory() + "/src"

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
    ruff check src --select D
    ruff format --check
    lint-imports
    pyrefly check
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets --locked -- -D warnings

test:
    cargo test --workspace --locked
    python -m pytest -q

check: lint test

coverage:
    python -m pytest --cov=zukunft --cov-report=term-missing

docs:
    python tools/check_coverage.py
    python tools/check_api.py
    python -m pytest -q --doctest-modules src/zukunft
    zensical build --clean

[positional-arguments]
bench suite="smoke" *args:
    PYTHONHASHSEED=82 python -m pytest benchmarks --suite "$@"

benchmark-check path="":
    result="{{path}}"; python -m benchmarks.verify "${result:-benchmarks/results/$(cat benchmarks/results/latest.txt)}"

rust-coverage:
    bash tools/rust_coverage.sh

release-check *reports:
    just check
    python -m pytest -q tests --doctest-modules src/zukunft --cov=zukunft --cov-report=term-missing
    if [[ -n "{{reports}}" ]]; then coverage combine --append --keep {{reports}}; fi
    coverage report --show-missing --fail-under=100
    just rust-coverage
    just benchmark-check
    just docs
    just wheel
