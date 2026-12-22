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

A development environment needs CPython 3.13, the toolchain in
`rust-toolchain.toml` and just. Run `just build` to create `.venv` and install
the package and development tools with `maturin develop`. Run `just sync` to
include every extra and dependency group. After editing Rust, run `just build`
for a debug build or `just build-release` for an optimized build.
The source checkout includes the full contributor instructions in
`CONTRIBUTING.md` and the commands in `justfile`.

Export public objects through `__all__` and give each a NumPy-style docstring
with a runnable example. mkdocstrings renders the [API reference](../reference/api/index.md)
from those exports. Update the relevant tutorial or how-to guide and link it
from the [feature guide](../reference/index.md). Clear notebook outputs before
committing. `just docs` runs the docstring and Markdown examples with pytest,
then builds the site and executes the notebooks with Zensical.

## Verification

| Change | Evidence |
| --- | --- |
| Source or API | Formatting, linting, type checks, import boundaries and generated API entries |
| Data or model behavior | Unit, property, integration and inline reference tests |
| Optional dependency | Isolated tests for its extra and combined Python line coverage |
| Numerical kernel | Rust unit tests and Python tests of the Polars plugin |
| Forecast performance | ASV comparisons with the release extension on the same machine |

The [benchmark report](../benchmarks/results.md) shows runtime and peak
memory across libraries and commits. Follow the
[ASV guide](https://github.com/AnH0ang/zukunft/blob/main/benchmarks/README.md)
to record new results.

The **Tests** workflow runs the core Python and Rust suites once on
Linux with Python 3.13. Run `just test-python tests/reference` to check the
inline references. Run `just build --extras gbm,torch` first to include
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
The **CI** workflow uses maturin to build a source distribution and one
CPython 3.13 stable-ABI wheel per platform on pull requests and pushes to
`main`. The matrix covers Linux with glibc and musl
on x86-64 and ARM64, macOS on Intel and Apple silicon, and Windows on x86-64.
The workflow checks every wheel's ABI tag.

Run **Wheels and release** manually to call the same build jobs. The optional
TestPyPI input enables a separate trusted publisher. Wait for this dry run
and the applicable CI checks to pass on the same commit before
tagging. A pushed version tag must match the
built distributions before the PyPI publisher can run. The GitHub release
uses the changelog and attaches the distributions. The documentation
workflow deploys the tagged site to GitHub Pages. You can also publish the
site independently by running **Documentation** manually on `main`.
These publication jobs
require the corresponding repository environments and hosting settings.
