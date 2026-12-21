"""Execute every committed tutorial from a clean kernel without saving output."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

for path in sorted(Path("docs").rglob("*.ipynb")):
    notebook = nbformat.read(path, as_version=4)
    if any(cell.get("outputs") for cell in notebook.cells):
        raise SystemExit(f"Clear outputs in {path} before committing")
    NotebookClient(notebook, timeout=60, kernel_name="python3").execute()
