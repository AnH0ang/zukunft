"""Refresh the saved outputs of documentation notebooks."""

import re
import sys
from glob import glob
from pathlib import Path

import nbformat
from nbclient import execute


def run(path: Path) -> None:
    sys.stderr.write(f"Running {path}\n")
    notebook = nbformat.read(path, as_version=4)
    metadata = notebook.metadata.copy()
    execute(notebook, cwd=str(path.parent), record_timing=False)
    notebook.metadata = metadata

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        results = []
        for output in cell.outputs:
            if output.get("name") == "stderr":
                sys.stderr.write(output.text)
                continue
            # Altair generates a random HTML element ID on every run.
            data = output.get("data", {})
            if "text/html" in data:
                chart_id = f"altair-viz-{cell.id}-{len(results)}"
                data["text/html"] = re.sub(r"altair-viz-[0-9a-f]{32}", chart_id, data["text/html"])
            results.append(output)
        cell.outputs = results

    nbformat.write(notebook, path)


if __name__ == "__main__":
    for filename in sys.argv[1:] or sorted(glob("docs/**/*.ipynb", recursive=True)):
        run(Path(filename))
