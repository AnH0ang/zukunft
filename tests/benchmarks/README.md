# Benchmarks

The [comparisons](comparisons) time the same workloads in zukunft and other
libraries. The [tasks](tasks) isolate individual zukunft operations. Both suites
use `@pytest.mark.benchmark`. Plain `pytest` and coverage runs deselect them.

## Run locally

From the repository root, install the locked dependencies and build the release
extension. If you already ran `just sync`, skip the first command.

```sh
uv sync --locked --no-install-project --group benchmark
just build-release
just benchmark
```

For tasks alone, replace `--group benchmark` with `--group benchmark-tools`
and run `just benchmark -k tasks`. This avoids installing the comparison libraries.

```sh
just benchmark -k comparisons
just benchmark -k 'AutoTheta and backtest'
just benchmark --benchmark-disable
just benchmark --benchmark-json=results.json
just benchmark --codspeed --codspeed-warmup-time=0.1 --codspeed-max-time=1
```

The recipe selects `pytest tests/benchmarks -m benchmark`, limits worker pools
before imports and groups local timings by operation and parameters.
`--benchmark-disable` checks each case once without timing it. The JSON report
includes MAE and RMSE in `extra_info` for each forecast and backtest. The
`--codspeed` command writes local timings under `.codspeed/`.

## Add a case

Following [functime's benchmarks](https://github.com/functime-org/functime/blob/main/tests/test_benchmarks.py),
give each implementation its own test. Use the same
`@pytest.mark.benchmark(group="...")` and fixture parameters for both sides.
Keep paths, function names and parameter IDs stable so CodSpeed can match runs.
Import optional libraries inside fixtures or tests so core collection stays independent.

Prepare inputs and conversions before calling `benchmark`. Put the full operation
inside the call, including `.collect()` for lazy queries. Each repetition must
perform the work again. Check the returned values after timing. Use the
`score` fixture for forecast comparisons so either side can run on its own.

## CI and CodSpeed

The [workflow](../../.github/workflows/codspeed.yml) runs both suites on changes
to the package, Rust crates, benchmark code, dependencies or build configuration.
It runs on ready pull requests targeting `main`, on pushes to `main` and on manual
dispatch. New PR commits cancel superseded runs.

The job has 15 minutes for installation, the release build, measurement and upload.
CodSpeed targets 0.1 seconds of warm-up and one second of measurement per case.
A slow fit can exceed that target because each call runs to completion.
Check the slowest cases in the job log when expanding the suite.

The action authenticates with [GitHub OIDC](https://codspeed.io/docs/integrations/ci/github-actions/configuration)
and uploads wall times to [CodSpeed](https://app.codspeed.io/AnH0ang/zukunft).
A run on `main` establishes a baseline for new benchmark IDs.
See the [workload descriptions](../../docs/benchmarks/results.md) for comparison settings.
