# Run the benchmarks

`just benchmark` measures zukunft [tasks](tasks) such as fitting and predicting.
`just benchmark-comparisons` runs the [paired workloads](comparisons) in
zukunft and other libraries. The default test and coverage runs exclude both.

## Prepare a local run

Run these commands from the repository root. If you already ran `just sync`,
skip the first command. Running `uv sync` changes the packages installed in
your development environment.

```shell
uv sync --locked --no-install-project --group benchmark-tools
just build-release
just benchmark
```

For comparisons, use `--group benchmark` in the first command. This includes
the benchmark tools and the other libraries. Build the release extension
and run `just benchmark-comparisons`.

## Select a workload

Both commands accept pytest arguments. They set a fixed Python hash seed
and limit worker pools before importing libraries.

| Goal | Command |
| --- | --- |
| Time tabular feature, transform, and forecast tasks | `just benchmark -k tabular` |
| Time interval predictions | `just benchmark -k predict_intervals` |
| Time AutoTheta backtests | `just benchmark-comparisons -k 'AutoTheta and backtest'` |
| Check each task once without timing it | `just benchmark --benchmark-disable` |
| Save comparison timings and error metrics | `just benchmark-comparisons --benchmark-json=results.json` |
| Use CI's CodSpeed timing settings | `just benchmark --codspeed --codspeed-warmup-time=0.5 --codspeed-max-time=3` |

Locally, pytest-benchmark warms up each case, batches fast calls into rounds
of at least 5 ms and measures at least five rounds with garbage collection
disabled. Compare the median and interquartile range (IQR) across runs.
The JSON report includes MAE and RMSE in `extra_info` for forecast and
backtest cases. CodSpeed writes local timings to `.codspeed/`.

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

The [benchmark workflow](../../.github/workflows/codspeed.yml) runs tasks
on ready pull requests and pushes to `main` that change the package, Rust
crates, benchmarks, dependencies, or build configuration. New commits on a
pull request cancel superseded runs. Comparisons run on Mondays at 04:17 UTC.
To run either suite on demand, choose **Actions → CodSpeed → Run workflow**
and select `tasks` or `comparisons`. To check the time budget on a cold build,
select **Build from an empty Rust cache**. This skips the shared Rust cache
and starts with an empty Cargo home. Python caching stays enabled.

The 10-minute job limit covers installation, the release build, measurement,
and upload. CI pins the benchmark process to one CPU. CodSpeed times one
call per round and uses the warm-up to estimate how many rounds fit in the
measurement window. Each case targets 0.5 seconds of warm-up and 3 seconds
of measurement. Check the slowest cases in the job log before expanding
the suite.

The same timing targets apply to comparisons except for AutoTheta. A single
backtest can take longer than three seconds, so both libraries get one
warm-up and five measured rounds per AutoTheta case with either timing tool.

The action authenticates with [GitHub OIDC](https://codspeed.io/docs/integrations/ci/github-actions/configuration)
and uploads timings to [CodSpeed](https://app.codspeed.io/AnH0ang/zukunft).
A run on `main` establishes a baseline for new benchmark IDs.

For tabular changes, compare `Direct` fitting and cached prediction separately.
Check both `Recursive` prediction cases because lag updates and trailing windows
use different code paths. The regular tests also count rows read during `Direct`
fitting and prediction, so a repeated scan fails CI regardless of runner speed.
See the [workload descriptions](../../docs/benchmarks/results.md) for the
comparison settings.
