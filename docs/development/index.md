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

Changes to a public object need a NumPy-style docstring, an executable
example, a reference entry and a tutorial or how-to section. The docs
coverage map connects each implementation topic to a notebook. Example
notebooks are stored with outputs cleared. Zensical executes them during
the build.

## Verification

| Change | Evidence |
| --- | --- |
| Source or API | Formatting, linting, type checks, import boundaries and generated API entries |
| Data or model behavior | Unit, property, integration and golden reference tests |
| Optional dependency | Isolated tests for its extra and combined Python line coverage |
| Numerical kernel | Rust tests and coverage from both direct calls and the instrumented Polars plugin |
| Forecast performance | Repeated runs with the release extension and a fixed benchmark machine |

The [verification report](verification.md) describes the checks that ran
and the scope of the published comparisons. The [benchmark notebook](../benchmarks/results.ipynb)
reads stored measurements.

The nightly **Reference parity** workflow regenerates the statistical
fixtures on Apple Silicon using the latest reference packages. This keeps
the platform and numerical libraries consistent with the published
comparisons. The **Tests** workflow checks the saved vectors on Linux,
macOS and Windows. ARCH and GARCH use a native reference for each solver
and platform combination.

## Distribution

The workspace version in `Cargo.toml` supplies the Python package version.
Update `Cargo.lock`, the source-only version fallback in
`src/zukunft/__init__.py` and `CHANGELOG.md` together with that version.
The release workflow builds a source distribution and one CPython 3.13
stable-ABI wheel per platform. The matrix covers Linux with glibc and musl
on x86-64 and ARM64, macOS on Intel and Apple silicon, and Windows on x86-64.
The same wheel is tested on each supported CPython minor release.

Running **Wheels and release** manually builds and tests artifacts. The optional
TestPyPI input enables a separate trusted publisher. Wait for this dry run,
Lint, Tests, Documentation and Benchmark to pass on the same commit before
tagging. A pushed version tag must match the
built distributions before the PyPI publisher can run. The GitHub release
uses the changelog and attaches the distributions. The documentation
workflow deploys the tagged site to GitHub Pages. You can also publish the
site independently by running **Documentation** manually on `main`.
These publication jobs
require the corresponding repository environments and hosting settings.
