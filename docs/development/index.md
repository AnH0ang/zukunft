# Development and release

## Architecture

The Python package in `src/zukunft` defines the panel contract, forecast
procedure, evaluation and optional adapters. Statistical algorithms live in
the `zukunft-core` Rust crate. The `zukunft-plugin` crate exposes the bridge to
Polars. Python model specifications can be imported without loading the
optional estimator, training or checkpoint libraries.

The [execution model](../explanation/execution.md) describes the boundary
between a lazy query and model training. The [custom model guide](../how-to/model.ipynb)
illustrates the local model protocol.

## Contributing

A development environment needs CPython 3.13 or newer, the toolchain in
`rust-toolchain.toml`, uv and just. Rust edits require a fresh development
build. The source checkout includes the full contributor instructions in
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
| Data or model behavior | Unit, property, integration and golden reference tests |
| Optional dependency | Isolated tests for its extra and combined Python line coverage |
| Numerical kernel | Rust tests and coverage from both direct calls and the instrumented Polars plugin |
| Forecast performance | ASV comparisons with the release extension on the same machine |

The [benchmark report](../benchmarks/results.md) shows runtime and peak
memory across libraries and commits. Follow the
[ASV guide](https://github.com/AnH0ang/zukunft/blob/main/benchmarks/README.md)
to record new results.

The **Tests** workflow runs the core Python and Rust suites once on
Linux with Python 3.13. The nightly **Reference parity** workflow runs
the reference tests on the same platform with current upstream packages
and stable Polars. It refreshes the Linux volatility, neural, tabular,
TimeGPT, metric, feature and hierarchy fixtures in the checkout.
The other statistical checks use the saved forecasts from Apple Silicon
to preserve the numerical backend used for the published comparisons.

The statistical comparisons start from 60 synthetic histories and ten
fixed competition series. Each competition sample contains the last 72
training values (or the entire history if shorter), the seasonal period
and the official holdout. To refresh the published statistical fixtures,
run `generate.py`, `tbats.py` and `mfles.py` from `tools/reference/` in
that order on the benchmark machine with the `reference` group installed.
The generators read `tests/reference/data/competition_inputs.json`.
To reconstruct the inputs from the published archives,
run `uv run python tools/reference/competition_inputs.py` with an empty
`ZUKUNFT_CACHE` directory. The loader checks each archive against its
SHA-256 digest.

## Distribution

The workspace version in `Cargo.toml` supplies the Python package version.
Update `Cargo.lock`, the source-only version fallback in
`src/zukunft/__init__.py` and `CHANGELOG.md` together with that version.
The release workflow builds a source distribution and one CPython 3.13
stable-ABI wheel per platform. The matrix covers Linux with glibc and musl
on x86-64 and ARM64, macOS on Intel and Apple silicon, and Windows on x86-64.
The workflow checks every wheel's ABI tag and smoke tests the four Linux
wheels on Python 3.13.

Running **Wheels and release** manually builds and tests artifacts. The optional
TestPyPI input enables a separate trusted publisher. Wait for this dry run
and the applicable CI checks to pass on the same commit before
tagging. A pushed version tag must match the
built distributions before the PyPI publisher can run. The GitHub release
uses the changelog and attaches the distributions. The documentation
workflow deploys the tagged site to GitHub Pages. You can also publish the
site independently by running **Documentation** manually on `main`.
These publication jobs
require the corresponding repository environments and hosting settings.
