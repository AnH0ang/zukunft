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

For pull requests to `main`, **Tests** runs `just test` and an isolated
package smoke test on Linux with Python 3.13 and the locked core and
development dependencies. Tests for missing extras skip automatically.
When changing an optional integration, add its extra locally with
`uv sync --locked --extra <name>` and run `just test` again.

## Source layout

Each public forecasting model has a module under `src/zukunft/models/`.
For example, `statistical/auto_arima.py` defines `AutoARIMA`. Both
`zukunft.models.AutoARIMA` and `zukunft.models.statistical.AutoARIMA`
refer to that class. When adding a model, import it and include its name in
`__all__` in both the family and model package initializers. The family list
sets the order in the [model catalogue](docs/reference/models.md).

| Family | What belongs in the model module | Shared code |
| --- | --- | --- |
| `statistical/` | Parameters, validation and kernel settings | `_base.py` binds periods and builds Polars expressions. Numerical routines live in `crates/zukunft-core/src/`. |
| `tabular/` | Strategy-specific training rules and prediction | `Tabular.fit` in `_base.py` trains groups, `_estimators.py` adapts regressors and `_fitted.py` stores fitted state. |
| `neural/` | Architecture settings, PyTorch layers, forward pass and the optional tuning function exported by `zukunft.spaces` | `_windows.py`, `_training.py` and `_losses.py` handle training. |
| `pretrained/` | Checkpoint loading, input capabilities and inference | `_base.py` manages context and fitted state. `_outputs.py` converts predictions and interpolates quantiles. |
| `combined/` | Member selection, model-specific fitting and aggregation | `_base.py` defines how named and nested models work with `_engine.py` and `forecaster.py`. |

Keep each neural architecture in its model file. For example, `neural/nbeats.py`
defines the `NBEATS` specification, its residual blocks and the `nbeats` search
space. Import PyTorch and define the network inside `_build` so users can
configure the model without installing PyTorch.

Time-series calculators live in public modules under `src/zukunft/ts/`, grouped
by topic. For example, `zukunft.ts.summary.mean` is also available as
`zukunft.ts.mean`. Export new calculators from `ts/__init__.py` and add them
to the relevant presets in `ts/presets.py`.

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
- Run the relevant benchmark suite with `just bench`. Record the host,
  dataset, model, sample size, lock file and thread count with published results.

## Release notes

Release Drafter updates the [draft](https://github.com/AnH0ang/zukunft/releases)
on pushes to `main`. It includes merged PRs and direct commits. Use a short
user-facing PR title. Labels and Conventional Commit titles both work.

| Change | Label or title | Suggested bump |
| --- | --- | --- |
| Breaking change | `breaking-change` or `feat!:` | Major |
| Feature | `enhancement` or `feat:` | Minor |
| Fix | `bug` or `fix:` | Patch |
| Performance | `perf:` | Patch |
| Documentation | `documentation` or `docs:` | Patch |
| Maintenance | `dependencies`, `chore:`, `ci:`, `build:`, `refactor:` or `test:` | Patch |

Other titles land in **Other changes**. The highest suggested bump wins.
Use `skip-changelog` or a `chore(release):` title for release housekeeping.
Run **Release Drafter** manually on `main` to refresh after relabeling.

Add highlights, migration advice and numerical tolerance changes to a
`## Unreleased` section at the top of `CHANGELOG.md`. The workflow regenerates
the draft at the tagged commit, so keep edits in the changelog and PR titles.

## Prepare a release

1. Review the draft and choose the version. Run `just prepare-release 0.2.0`
   with that version. It renames the nonempty `## Unreleased` section, updates
   the workspace version, refreshes `Cargo.lock` and sets the Python fallback.
   Review the diff and merge the candidate into `main`.
2. For a prerelease, use a Cargo version such as `0.2.0-rc.1`. Its Python
   version and changelog heading are `0.2.0rc1` and its tag is `v0.2.0rc1`.
   Similarly, `-alpha.1` becomes `a1` and `-beta.1` becomes `b1`. Prereleases
   go to PyPI and get a separate GitHub prerelease.
3. Complete the checks below. Push the version tag only when ready to publish.
   Leave the draft unpublished in GitHub.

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

Run **Wheels and release** manually on `main` with TestPyPI disabled. It
checks all seven wheels' ABI tags and smoke tests the four Linux wheels
on Python 3.13. It checks the wheels and source distribution with Twine
and saves `release-bundle`.
The optional TestPyPI upload requires its own trusted publisher and
`testpypi` environment.

Wait for the manual build and the **Lint**, **Tests**, **Documentation** and
**Benchmark** push runs to pass on that exact `main` commit. The tag workflow
checks these runs before building. For example, to publish version 0.2.0
after checking out the verified commit, run

```sh
git tag -a v0.2.0 -m "zukunft 0.2.0"
git push origin refs/tags/v0.2.0
```

The tag starts a fresh build. PyPI receives the verified files through
trusted publishing. The GitHub job refreshes the draft for the tagged SHA,
adds that version's changelog highlights, attaches the same distributions
and `SHA256SUMS`, then publishes it. If this last job fails after PyPI
succeeds, rerun the failed job to reuse the bundle. The documentation
workflow deploys the tagged site independently.

### Repository setup

Configure GitHub Pages to deploy from Actions. Register PyPI's trusted
publisher for `AnH0ang/zukunft`, workflow `release.yml`, environment `pypi`.
Use a pending publisher for the first publication. Restrict deployments
to `pypi` to version tags and restrict who can create or change `v*` tags
with a GitHub ruleset. Protect `main` and review release workflow changes.
