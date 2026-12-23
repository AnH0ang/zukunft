# Development and release

## Architecture

The Python package in `zukunft` defines the panel contract, forecast
procedure, evaluation and optional adapters. Statistical algorithms live in
the `zukunft-core` Rust crate. The `zukunft-plugin` crate exposes the bridge to
Polars. Python model specifications can be imported without loading the
optional estimator, training or checkpoint libraries.

The [execution model](../explanation/execution.md) describes the boundary
between a lazy query and model training. The [custom model guide](../how-to/model.ipynb)
illustrates the local model protocol.

## Contributing

A development environment needs CPython 3.13 or newer, the toolchain in
`rust-toolchain.toml`, uv and just. Run `just sync` to install all extras and
dependency groups in `.venv`. After editing Rust, run `just build` for a debug
build or `just build-release` for an optimized build.
The source checkout includes the full contributor instructions in
`CONTRIBUTING.md` and the commands in `justfile`.

Export public objects through `__all__` and give each a NumPy-style docstring.
mkdocstrings renders the [API reference](../reference/api/index.md)
from those exports. Update the relevant tutorial or how-to guide and link it
from the [feature guide](../reference/index.md).

`just docs` tests the Python examples in `docs/technical` with pytest, then
builds the site using the outputs saved in each notebook. To update those
outputs, run `just docs-notebooks` for all notebooks or pass specific paths,
for example `just docs-notebooks docs/tutorials/backtesting.ipynb`. Review
and commit the updated `.ipynb` files with their outputs.

## Verification

| Change | Evidence |
| --- | --- |
| Source or API | Formatting, linting, type checks, import boundaries and generated API entries |
| Data or model behavior | Unit, property, integration and inline reference tests |
| Optional dependency | Isolated tests for its extra and combined Python line coverage |
| Numerical kernel | Rust unit tests and Python tests of the Polars plugin |
| Forecast performance | pytest benchmarks with the release extension and CodSpeed comparisons |

The **CodSpeed** workflow runs [library comparisons and zukunft tasks](../benchmarks/results.md)
on ready pull requests and pushes to `main` that change the package, benchmarks
or build inputs. Manual dispatch runs both suites on demand. See the
[benchmark guide](https://github.com/AnH0ang/zukunft/tree/main/tests/benchmarks)
for local timing and the [CodSpeed dashboard](https://app.codspeed.io/AnH0ang/zukunft)
for runtime trends.

The **Tests and quickstart** workflow builds a Linux wheel and runs the Rust
tests once. Python 3.13, 3.14 and 3.15 each run the README forecast,
feature examples and core tests against that wheel.
Run `just test-python tests/reference` to check the
inline references. Run `uv sync --locked --extra gbm --extra torch` first to include
the optional models. The nightly **Reference parity** workflow runs those tests
with the optional models.

Keep the input and expected values together in the test. Each history
and its forecast horizon must fit within 99 points. For a new numerical
case, use an independent implementation from the `reference` dependency
group to check the result, then record its version and the expected values
inline. Review any changes to the numbers against that implementation.
Running the tests requires no reference libraries or fixture preparation.

## Distribution

The workspace version in `Cargo.toml` supplies the Python package version.
Update `Cargo.lock`, the source-only version fallback in
`zukunft/__init__.py` and `CHANGELOG.md` together with that version.
The release workflow builds a source distribution and one CPython 3.13
stable-ABI wheel per platform. The matrix covers Linux with glibc and musl
on x86-64 and ARM64, macOS on Intel and Apple silicon, and Windows on x86-64.
The workflow checks every wheel's ABI tag.

**Release Drafter** groups merged pull requests and direct commits on `main`
by title and label. Review the draft before tagging. Run **Wheels and
release** manually to build the distributions. The optional
TestPyPI input enables a separate trusted publisher. Wait for this dry run
and the applicable CI checks to pass on the same commit before
tagging. A pushed version tag must match the
built distributions before the PyPI publisher can run. After PyPI publication,
the workflow refreshes the draft at the tagged commit, attaches the
distributions and publishes the GitHub release.

The **Documentation** workflow builds and checks the site on pull requests
to `main`. Every push to `main`, including a merge, deploys the site to GitHub
Pages once the checks pass. Pushing a `v*` tag or running the workflow
manually on `main` also deploys the site. These publication jobs require
the corresponding repository environments and hosting settings.
