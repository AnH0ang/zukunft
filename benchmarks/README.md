# Forecast benchmarks

Build the optimized extension and run [pytest-benchmark](https://pytest-benchmark.readthedocs.io/)
from the repository root.

```sh
uv sync --python 3.13 --locked --extra gbm --extra torch
uv run --no-sync maturin develop --release --locked
just bench -k small
```

`just bench` runs both panel sizes, 4 and 128 series. Each series has 128
observations and an eight-step holdout. The data is synthetic and seeded,
so a run needs no downloads. Without the GBM or Torch extras, pytest skips
the corresponding tests. Run `just bench --collect-only -q` to see the cases.
A plain `python -m pytest` runs the correctness tests in `tests/`.

## Compare revisions

Run the same selection on the same idle machine. Rebuild the release
extension after switching revisions. Both recipes forward arguments to pytest.

```sh
just bench -k small --benchmark-json=target/base.json
# After switching revisions and rebuilding
just bench -k small --benchmark-compare=target/base.json --benchmark-json=target/candidate.json
```

CI uploads native JSON for the small cases on pull requests and pushes to
main, and for both sizes nightly. Timings are informational. Compare two
downloaded reports with `uv run --no-sync pytest-benchmark compare --between=median base.json candidate.json`.

## Competition comparisons

Run these separately when preparing a release or investigating a specific
model. The first run downloads the selected datasets.

```sh
uv sync --python 3.13 --locked --extra gbm --extra torch --group reference
uv run --no-sync maturin develop --release --locked
just compare -k 'statistical and m4.monthly and AutoCES'
just compare --benchmark-json=target/release.json
```

Each row in [comparisons.csv](comparisons.csv) runs once per library.
Both use the same series in sorted key order. A blank sample selects all
eligible series. The sizes match the largest common samples in the December
2026 report. Backtests use five disjoint holdouts. Neural models use 128
series and 100 CPU updates. The LightGBM models use 100 trees, lags 1, 2 and
the seasonal period, a seven-step rolling mean and the same calendar inputs.

Run serially with one numerical thread. Each comparison uses a fresh model
for one warmup and each of three timed rounds. Loading data, constructing
models and scoring the final forecast happen outside the timer. Read warm
seconds per operation from `stats.median` and scores from `extra_info`.
MASE uses the history before each cutoff. M4 OWA uses Naive2 as the baseline.

The manual **Benchmark** workflow on main uploads the full comparison
report from the self-hosted runner. To publish a reviewed run, save the
complete JSON in `benchmarks/results/`, point `latest.txt` at its filename
and check the [results notebook](../docs/benchmarks/results.ipynb).
The archived Apple M2 Pro reports used separate processes and also measured
cold starts, fit, prediction and peak memory. Their environments are in
`locks/`. Compare revisions using the same measurement protocol.

For independent accuracy diagnostics, run `python -m tools.reference.diagnose`
and `python -m tools.reference.neural` in the reference environment.
