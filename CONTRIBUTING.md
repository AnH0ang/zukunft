# Contributing to zukunft

Use Python 3.13 or later, Rust from `rust-toolchain.toml`, uv and just.
Run `just setup` from the repository root. For local work on the optional
families use `uv sync --python 3.13 --locked --extra gbm --extra torch --extra tune --extra plots --extra holidays --group docs`.
Run `just build` after editing Rust. The extension and the installed Polars
runtime must use compatible plugin interfaces.

Run `just format` before `just check`. Add type annotations, a short NumPy
docstring and a runnable example to public objects, export them through
`__all__`, and link to a guide or tutorial. Keep notebooks free of output.
Build the documentation with `just docs`. Run `just coverage` to see uncovered
Python lines.

## Forecasting changes

- Keep roles explicit and sort before any order-sensitive aggregation.
- Always mask through `Panel.as_of`. Test with shuffled history and a changed
  value after the cutoff.
- Use Polars expressions for data movement and Rust for statistical recursions.
  Keep optional libraries out of core imports.
- Add a small regression case for a numerical correction. Reproduce the
  discrepancy before changing the algorithm. Run reference generators in
  the reference dependency group and store the golden values and versions.
  Run `uv run --no-sync python tools/reference/volatility_host.py` before
  the first test run on a platform without a checked-in volatility fixture.
  It runs StatsForecast in an isolated environment with the host's SciPy
  and NumPy versions. For SciPy 1.16 and later on Linux x86-64, use
  the same OpenBLAS kernel for generation and testing. The filename
  records the kernel loaded by SciPy.
- Time local changes with `just bench` or select a workload with
  `just bench -k predict`. Use `just bench-smoke` for the isolated CI checks
  and `just bench-release --suite <suite>` for release measurements.
  Record the host, dataset, model, sample size, lock file and thread count
  with published results.

See the [implementation guide](IMPLEMENATION_GUIDE.md) for the numerical
tolerances, benchmark protocol, and release coverage targets.

## Release verification

Run `just rust-coverage` on macOS or Linux with cargo-llvm-cov 0.9.4 and
the rustup component llvm-tools-preview installed. The script runs both
the Rust unit tests and Python tests against an isolated, instrumented
Polars plugin. It fails below 90% line coverage.

Use `just release-check` with the development, documentation and model
dependencies installed. The Python release threshold is 100% across the
core and extras. When optional runtimes require separate environments,
pass their coverage data files, including the source-only smoke run, as
arguments to `just release-check`. The recipe combines their measurements
with the main test run before checking the threshold.

Follow the [benchmark protocol](benchmarks/README.md) to record the six
suites. Run `just benchmark-check` to validate the report selected by
`benchmarks/results/latest.txt` or pass a specific JSON file as an argument.
The release recipe includes this check. Review the numerical diagnostics
and the generated documentation before tagging a release.

Run the Wheels and release workflow manually on the candidate revision
with TestPyPI disabled. It installs each of the seven wheels in a clean
environment on every supported CPython version. Confirm that GitHub Pages
uses the Actions deployment source and that PyPI trusts the
`AnH0ang/zukunft` repository, `release.yml` workflow and `pypi` environment.
For the first publication, register a pending publisher in the PyPI account.
Wait for Lint, Tests, Documentation, Benchmark and the dry run of Wheels
and release to pass on that exact commit before pushing the version tag.
Pushing the corresponding `v` tag triggers another wheel build, smoke tests,
publication, the GitHub release and documentation deployment.
