# Benchmarks

From the repository root, install the comparison libraries and build the
optimized Rust extension. If you already ran `just sync`, skip the first command.

```sh
uv sync --locked --no-install-project --group benchmark --extra gbm --extra torch
just build-release
just benchmark
```

`just benchmark` runs [pytest-benchmark](https://pytest-benchmark.readthedocs.io/en/latest/usage.html)
and accepts pytest options. The regular test and coverage runs skip this directory.

```sh
just benchmark --benchmark-disable    # Check each case once without timing
just benchmark -k AutoTheta           # Measure both libraries at both panel sizes
just benchmark --codspeed -k nhits    # Exercise pytest-codspeed locally
```

Keep dataset generation, conversions and model setup outside the `benchmark`
call. Check the returned result after measurement. Use stable parameter names
for libraries, models and input sizes so CodSpeed can match cases across commits.
See the [workloads](../../docs/benchmarks/results.md) for the comparison settings.

## Results on CodSpeed

The [CodSpeed workflow](../../.github/workflows/codspeed.yml) uploads CPU
simulation and memory measurements to the
[dashboard](https://app.codspeed.io/AnH0ang/zukunft). Pushes to `main` establish
the baseline for pull requests. A manual run on `main` can seed the baseline.
Local pytest runs stay on your machine.

For a new repository, import it through [CodSpeed settings](https://app.codspeed.io/settings)
and grant the CodSpeed GitHub App access. The workflow uses
[GitHub OIDC](https://codspeed.io/docs/integrations/ci/github-actions/configuration)
for uploads, so it needs no stored API token.
