# Contribute to zukunft

## Contributing

Use Python 3.13, uv, just, and the Rust toolchain in `rust-toolchain.toml`.
Run the commands from the repository root. See the
[contributing guide](https://github.com/AnH0ang/zukunft/blob/main/CONTRIBUTING.md)
for the source layout and release process.

1. Run `just sync` to install all extras and development dependencies.
2. Run `just build` to compile the extension. For benchmarks or the full VN1 tutorial, use `just build-release`.
3. After you change the code, run `just fmt`, `just verify`, and `just test`. Rebuild the extension after you change Rust code.

## Update the documentation

For documentation work alone, install the documentation group and chart
dependencies. Add the [model extras](../reference/dependencies.md) for any
notebooks you plan to run.

```shell
uv sync --locked --group docs --extra plots
just build
just docs
```

`just docs` tests the README and Markdown examples, runs the offline
AirPassengers notebooks, and builds the site in strict mode.
`just docs-serve` previews the site locally. The site displays the outputs
saved in each notebook.

To update one notebook, follow these steps.

1. Run `just docs-notebooks docs/tutorials/backtesting.ipynb` with the path to your notebook. External datasets download on the first run.
2. Check the tables and charts. Remove local paths and training logs from the saved output.
3. Link the notebook from [Tutorials](../tutorials/index.md) or [How-to guides](../how-to/index.md) and add it to `zensical.toml`.
4. Run `just docs` again. Commit the notebook with its outputs.

The **Documentation** workflow checks the built site's internal links.
Successful builds on `main` deploy to GitHub Pages.

## Document a public API

Export each public object through `__all__`. Use type annotations and
the package's existing NumPy docstring format so mkdocstrings can render
the [API reference](../reference/api/index.md). For classes that use `attrs`,
`docs/docs_signatures.py` reads the generated constructor to get parameter
types and defaults. Add a runnable example to the relevant guide. Follow the
[Google developer documentation style guide](https://developers.google.com/style/highlights)
for the prose.

## Check model behavior

Run `just test-python tests/reference` to compare forecasts with the expected
values in the tests. For new numerical examples, use an independent
implementation from the `reference` dependency group. Record the version
and expected values in the test. Keep the history and horizon within 99
points in total.

For performance changes, [compare benchmark results](../benchmarks/results.md)
with the release build. The [benchmark guide](https://github.com/AnH0ang/zukunft/tree/main/tests/benchmarks)
lists the local commands and CodSpeed settings.
