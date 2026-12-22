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

# pytest-sugar 1.1.1 crashes on pytest 9.2's verbose terminal reports.
[group("Test")]
[doc("Run the Python suite without benchmarks")]
test-python *args:
    uv run --no-sync pytest -p no:sugar -vv --show-capture=no --tb=line "$@"

[group("Test")]
[doc("Run ASV benchmarks once without saving results")]
benchmark *args:
    uv run --no-sync asv run -E existing --quick --dry-run "$@"

[group("Test")]
[doc("Run the forecast and save/load example against the installed package")]
quickstart:
    uv run --no-sync python -I tools/smoke.py

[group("Test")]
[doc("Show uncovered Python lines")]
coverage *args:
    uv run --no-sync pytest --cov=zukunft --cov-report=term-missing "$@"

[group("Test")]
[doc("Check Rust coverage across unit tests and Python plugin calls")]
rust-coverage:
    uv run --no-sync bash tools/rust_coverage.sh

[group("Docs")]
[doc("Test examples and build the documentation")]
docs: docs-test docs-build

[group("Docs")]
[doc("Test examples in docstrings and Markdown")]
docs-test *args:
    uv run --no-sync pytest -q --doctest-modules zukunft --codeblocks docs/technical "$@"

[group("Docs")]
[doc("Build the documentation and benchmark report")]
docs-build:
    uv run --no-sync zensical build --clean --strict
    uv run --no-sync asv publish

[group("Docs")]
[doc("Serve the documentation locally")]
docs-serve *args:
    uv run --no-sync zensical serve "$@"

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
release-check *reports: verify test-rust && rust-coverage docs-build wheel
    uv run --no-sync pytest -q tests --doctest-modules zukunft --codeblocks docs/technical --cov=zukunft --cov-report=
    if [ "$#" -gt 0 ]; then uv run --no-sync coverage combine --append --keep "$@"; fi
    uv run --no-sync coverage report --show-missing --fail-under=100
