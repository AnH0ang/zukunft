# Contribute to zukunft

## Contributing

Use Python 3.13, uv, just, and the Rust toolchain in
[`rust-toolchain.toml`](https://github.com/AnH0ang/zukunft/blob/main/rust-toolchain.toml).
Run commands from the repository root.

1. Run `just sync` to install all extras and development tools in `.venv`.
   For core development only, run `uv sync --locked` instead.
2. Run `just build` after you change Rust code. Use `just build-release`
   for benchmarks and the full VN1 tutorial.
3. Run `just verify` for static checks and `just test` for Rust and Python tests.

The [contributing guide](https://github.com/AnH0ang/zukunft/blob/main/CONTRIBUTING.md)
describes the source layout and release process. To add a forecasting
model, start with the [custom model guide](../how-to/model.ipynb).

## Update the documentation

Use the [Google developer documentation style guide](https://developers.google.com/style/highlights)
for the site. Start a tutorial with a forecasting question. Show the data,
explain which periods you hold out, and interpret the error in the original
units. For a how-to guide, focus on one task and show how to check the result.

The [API reference](../reference/api/index.md) uses the package's
NumPy-style docstrings. Export public objects through `__all__` so
mkdocstrings can find them. The `docs/docs_attrs.py` extension reads
constructor signatures that attrs generates at runtime. Link new examples from the
[guide and reference index](../reference/index.md).

| Command | What it does |
| --- | --- |
| `just docs-test` | Runs the Python examples in the README and Markdown pages. |
| `just docs-notebooks docs/tutorials/backtesting.ipynb` | Runs one notebook and saves its outputs in place. |
| `just docs-notebooks` | Runs all notebooks, including those that download datasets or fit many models. |
| `just docs-build` | Builds the site with the saved notebook outputs. |
| `just docs` | Runs the Markdown examples and builds the site in strict mode. |
| `just docs-serve` | Starts a local preview. |

After you edit a notebook, run it and inspect the saved output. Remove
local paths and training logs before committing. The site build displays
saved results without running the cells.

## Verification

The **Tests and quickstart** workflow builds a Linux wheel, runs the Rust
tests, and checks the wheel on Python 3.13, 3.14, and 3.15. Each Python
version runs the Markdown examples and core tests.

Run `just test-python tests/reference` to check the numerical examples.
For a new test, keep the history and horizon under 100 observations
in total. Check the expected values with an independent implementation.
Record the values and the library version in the test. The nightly
**Reference parity** workflow includes the optional models.

To investigate runtime changes, [compare benchmarks](../benchmarks/results.md)
on the same workload and panel size.

## Publication

The **Documentation** workflow runs three offline AirPassengers notebooks,
builds the site, and checks internal links. Successful builds on `main`
and version tags deploy to GitHub Pages.

The **Release** workflow maintains a release pull request with
[release-please](https://github.com/googleapis/release-please). Merging it
publishes a source distribution and wheels for Linux, macOS, and Windows
to PyPI. To build them without publishing, run the **Wheels** workflow. See
[Releases](https://github.com/AnH0ang/zukunft/blob/main/CONTRIBUTING.md#releases)
before you publish a package.
