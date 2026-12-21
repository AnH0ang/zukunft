# Benchmarks

Run [Airspeed Velocity](https://asv.readthedocs.io/) from the repository root.
After `just setup`, register your machine once with `uv run asv machine`.
ASV builds a release wheel and installs the comparison libraries from
each revision's `uv.lock` in an isolated environment.

```sh
just bench                           # Try each case once on HEAD without saving
uv run asv run HEAD                  # Record measurements for the current commit
uv run asv continuous HEAD^ HEAD     # Compare two commits
uv run asv publish                   # Generate the interactive report
uv run asv preview                   # Serve the report locally
```

Use `uv run asv run -b StatsForecast HEAD` to select one library or
`uv run asv run -b forecasting.Forecast HEAD` to measure both sides of that
comparison. Each class uses a `library` parameter for the two implementations.
Prepare identical inputs in `setup` and measure the operation in a `time_*`
or `peakmem_*` method.

To update the [published results](https://anh0ang.github.io/zukunft/benchmarks/results/),
run the suite on the same machine and include the ASV files under
`benchmarks/results/` in your change. Check the machine name before sharing.
`just docs` runs `asv publish` after building the docs. The generated HTML
stays under `site/`.
