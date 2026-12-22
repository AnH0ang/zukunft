# Benchmarks

Run [Airspeed Velocity](https://asv.readthedocs.io/) from the repository root.
After `just sync`, activate `.venv` and register your machine once with `asv machine`.
ASV builds a release wheel and installs the comparison libraries from
each revision's `uv.lock` in an isolated environment.

```sh
just benchmark                # Try each case once in the current environment
asv run HEAD                  # Record measurements for the current commit
asv continuous HEAD^ HEAD     # Compare two commits
asv publish                   # Generate the interactive report
asv preview                   # Serve the report locally
```

Use `asv run -b StatsForecast HEAD` to select one library or
`asv run -b forecasting.Forecast HEAD` to measure both sides of that
comparison. Each class uses a `library` parameter for the two implementations.
Prepare identical inputs in `setup` and measure the operation in a `time_*`
or `peakmem_*` method.

Run **Benchmarks** manually in GitHub Actions to measure a selected revision
on a hosted Linux runner. Download the `asv-<commit>` artifact from the run.
The workflow leaves the published report unchanged. Use the same local
machine for comparisons across revisions because hosted runner hardware varies.

To update the [published results](https://anh0ang.github.io/zukunft/benchmarks/results/),
run the suite on the same machine and include the ASV files under
`benchmarks/results/` in your change. Check the machine name before sharing.
`just docs` runs `asv publish` after building the docs. The generated HTML
stays under `site/`.
