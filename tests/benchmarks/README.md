# Run the benchmarks

Use [comparisons](comparisons) to time the same workload in zukunft and
another library. Use [tasks](tasks) to measure individual operations such
as fitting or predicting. Both suites use `@pytest.mark.benchmark`.
The default test and coverage runs exclude them.

## Prepare a local run

Run these commands from the repository root. If you already ran `just sync`,
skip the first command. Running `uv sync` changes the packages installed in
your development environment.

```shell
uv sync --locked --no-install-project --group benchmark
just build-release
just benchmark
```

If you need only zukunft tasks, replace `--group benchmark` with
`--group benchmark-tools`. Build the release extension and run
`just benchmark -k tasks`.

## Select a workload

The `just benchmark` command runs `pytest tests/benchmarks -m benchmark`.
It limits worker pools before importing libraries and groups the timings
by operation and parameters.

| Goal | Command |
| --- | --- |
| Compare libraries | `just benchmark -k comparisons` |
| Time AutoTheta backtests | `just benchmark -k 'AutoTheta and backtest'` |
| Check each case once without timing it | `just benchmark --benchmark-disable` |
| Save timings and error metrics | `just benchmark --benchmark-json=results.json` |
| Run with CodSpeed | `just benchmark --codspeed --codspeed-warmup-time=0.1 --codspeed-max-time=1` |

The JSON report includes MAE and RMSE in `extra_info` for forecast and
backtest cases. The CodSpeed command writes local timings to `.codspeed/`.

## Refresh the published tables

After a full run, generate the Markdown tables from the JSON report.

```shell
just benchmark --benchmark-json=results.json
uv run --no-sync python tests/benchmarks/report.py results.json
```

Replace the tables from **10 series** through **Forecasting tasks** in the
[benchmark results](../../docs/benchmarks/results.md). Check the summary,
forecast errors, hardware, date, and commit against the new run. Keep the
raw JSON local because it includes the machine name.

## Add a comparison

Follow the pattern in [functime's benchmarks](https://github.com/functime-org/functime/blob/main/tests/test_benchmarks.py).

1. Give each implementation a separate test. Use the same
   `@pytest.mark.benchmark(group="...")` and fixture parameters for both.
2. Import optional libraries inside fixtures or tests so the core suite can
   collect tests without those libraries.
3. Prepare the inputs and convert formats before you call `benchmark`.
4. Include the full operation in the timed call. For a lazy query, call
   `.collect()` in each repetition.
5. Check the returned values after timing. Use the `score` fixture to
   evaluate each implementation independently.

Keep paths, function names, and parameter IDs stable so CodSpeed can match
runs across commits.

## Compare runs in CodSpeed

The [benchmark workflow](../../.github/workflows/codspeed.yml) runs both
suites on ready pull requests and pushes to `main` that change the package,
Rust crates, benchmarks, dependencies, or build configuration. You can also
run it manually. New commits on a pull request cancel superseded runs.

The job has 15 minutes for installation, the release build, measurement,
and upload. CodSpeed targets 0.1 seconds of warm-up and 1 second of
measurement per case. A slow fit can exceed that target because each call
runs to completion. Check the slowest cases before you expand the suite.

The action authenticates with [GitHub OIDC](https://codspeed.io/docs/integrations/ci/github-actions/configuration)
and uploads timings to [CodSpeed](https://app.codspeed.io/AnH0ang/zukunft).
A run on `main` establishes a baseline for new benchmark IDs.
See the [benchmark results](../../docs/benchmarks/results.md) for the
comparison settings.
