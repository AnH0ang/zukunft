set quiet
set positional-arguments

export VIRTUAL_ENV := justfile_directory() / ".venv"
export PATH := VIRTUAL_ENV / "bin" + ":" + env("PATH")

alias fmt := format
alias check := lint
alias setup := sync
alias bench := benchmark

[private]
default:
    just --list --unsorted

[private]
venv:
    if [ ! -x "$VIRTUAL_ENV/bin/pip" ]; then python3.13 -m venv --upgrade-deps "$VIRTUAL_ENV"; fi
    "$VIRTUAL_ENV/bin/python" -m pip install -q --group build

[doc("Install core and dev dependencies and build the extension with maturin")]
[group("Build")]
build *args: venv && check-deps
    maturin develop --locked --group dev "$@"

[private]
check-deps:
    python -m pip check

[doc("Build the extension in release mode")]
[group("Build")]
build-release *args:
    just build --release "$@"

[doc("Clean then perform a release build")]
[group("Build")]
rebuild: clean build-release

[doc("Remove build artefacts")]
[group("Build")]
clean:
    rm -rf build/ dist/ *.egg-info target/

[doc("Install all extras and dependency groups with maturin")]
[group("Dev")]
sync: venv && check-deps
    #!/usr/bin/env python
    import subprocess
    import tomllib

    with open("pyproject.toml", "rb") as file:
        project = tomllib.load(file)
    extras = ",".join(project["project"]["optional-dependencies"])
    groups = ",".join(project["dependency-groups"])
    subprocess.run(
        ["maturin", "develop", "--locked", "--group", groups, "--extras", extras],
        check=True,
    )

[doc("Update Cargo and upgrade the full Python environment within pyproject.toml ranges")]
[group("Dev")]
upgrade:
    cargo update
    PIP_UPGRADE=1 PIP_UPGRADE_STRATEGY=eager just sync

[doc("Format Python and sort imports, plus Rust for the full project")]
[group("Dev")]
format *path=".":
    ruff format "$@"
    ruff check --fix --unsafe-fixes --select I "$@"
    if [ "$1" = . ]; then cargo fmt --all; fi

[doc("Lint Python without autofix")]
[group("Dev")]
lint *args=".":
    ruff check "$@"

[doc("Type-check zukunft with Pyrefly")]
[group("Dev")]
typecheck *args="zukunft":
    pyrefly check "$@"

[doc("Check lint, types, formatting, imports, metadata and Rust")]
[group("Dev")]
verify: lint typecheck
    ruff format --check
    validate-pyproject pyproject.toml
    PYTHONPATH=. lint-imports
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
    pytest -vv --show-capture=no --tb=line "$@"

[doc("Run ASV benchmarks once without saving results")]
[group("Test")]
benchmark *args:
    asv run -E existing --quick --dry-run "$@"

[doc("Show uncovered Python lines")]
[group("Test")]
coverage *args:
    pytest --cov=zukunft --cov-report=term-missing "$@"

[doc("Test examples and build the documentation")]
[group("Docs")]
docs: docs-test docs-build

[doc("Test examples in docstrings and Markdown")]
[group("Docs")]
docs-test *args:
    pytest -q --doctest-modules zukunft --codeblocks docs/technical "$@"

[doc("Build the documentation and benchmark report")]
[group("Docs")]
docs-build:
    zensical build --clean --strict
    asv publish

[doc("Serve the documentation locally")]
[group("Docs")]
docs-serve *args:
    zensical serve "$@"

[doc("Build a release wheel and source distribution in dist/")]
[group("Release")]
wheel *args: venv
    maturin build --release --locked --sdist --out dist "$@"

[doc("Build with PyPI compatibility checks without uploading anything")]
[group("Release")]
publish-dry-run:
    just wheel --compatibility pypi

[doc("Check release readiness with optional extra Python coverage files")]
[group("Release")]
release-check *reports: verify test-rust && docs-build wheel
    pytest -q tests --doctest-modules zukunft --codeblocks docs/technical --cov=zukunft --cov-report=
    if [ "$#" -gt 0 ]; then coverage combine --append --keep "$@"; fi
    coverage report --show-missing --fail-under=100
