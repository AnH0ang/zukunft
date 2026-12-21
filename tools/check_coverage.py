"""Audit site navigation, executable examples and the generated model catalogue."""

import json
import re
import tomllib
from pathlib import Path

import zukunft as zk
from zukunft.models import combined, neural, pretrained, statistical, tabular

if __package__:
    from .model_catalogue import catalogue
else:
    from model_catalogue import catalogue

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def navigation_paths(entries: list) -> set[str]:
    """Collect file paths from all sections of the Zensical navigation tree."""
    paths = set()
    for entry in entries:
        if isinstance(entry, str):
            paths.add(entry)
        else:
            for value in entry.values():
                paths.update(navigation_paths(value if isinstance(value, list) else [value]))
    return paths


def check_site() -> set[str]:
    """Check navigation, run technical examples and return the notebook paths."""
    config = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))
    linked = navigation_paths(config["project"]["nav"])
    pages = {
        p.relative_to(DOCS).as_posix()
        for p in DOCS.rglob("*")
        if p.suffix in {".md", ".ipynb"} and ".ipynb_checkpoints" not in p.parts
    }
    if linked != pages:
        raise SystemExit(
            f"Missing from navigation: {sorted(pages - linked)}. "
            f"Missing files: {sorted(linked - pages)}"
        )
    for page in sorted((DOCS / "technical").glob("*.md")):
        text = page.read_text(encoding="utf-8")
        for block in re.finditer(r"^```python\n(.*?)^```$", text, flags=re.M | re.S):
            # Keep source line numbers in tracebacks. Each example stands alone.
            source = "\n" * text.count("\n", 0, block.start(1)) + block.group(1)
            exec(compile(source, str(page), "exec"), {"__name__": "__main__"})
    return {path for path in pages if path.endswith(".ipynb")}


def teaching_code(path: Path) -> str:
    """Collect code from an executable, output-free notebook."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = []
    for cell in cells:
        if cell.get("outputs") or cell.get("execution_count") is not None:
            raise SystemExit(f"Clear cell outputs and execution counts in {path}")
        if cell["cell_type"] == "code":
            code.append("".join(cell["source"]))
    if not code:
        raise SystemExit(f"No executable examples in {path}")
    return "\n".join(code)


def main() -> None:
    paths = check_site()
    guide = (DOCS / "reference/index.md").read_text(encoding="utf-8")
    linked = set(re.findall(r"\]\(\.\./([^()#]+\.ipynb)(?:#[^)]*)?\)", guide))
    if paths != linked:
        raise SystemExit(
            f"Missing from feature guide: {sorted(paths - linked)}. "
            f"Missing notebooks: {sorted(linked - paths)}"
        )

    code = {path: teaching_code(DOCS / path) for path in sorted(paths)}
    models = {n for n in zk.models.__all__ if isinstance(getattr(zk.models, n), type)}
    remaining = models.copy()
    for module, page in [
        (statistical, "tutorials/statistical.ipynb"),
        (tabular, "tutorials/tabular.ipynb"),
        (neural, "tutorials/neural.ipynb"),
        (pretrained, "tutorials/pretrained.ipynb"),
        (combined, "how-to/ensemble.ipynb"),
    ]:
        if page not in code:
            raise SystemExit(f"Missing model notebook: {page}")
        names = {n for n in module.__all__ if isinstance(getattr(module, n), type)}
        if names - models:
            raise SystemExit(f"Missing public model classes: {sorted(names - models)}")
        remaining -= names
        absent = names.difference(re.findall(r"\b\w+\b", code[page]))
        if absent:
            raise SystemExit(f"Missing model examples in {page}: {sorted(absent)}")
    if remaining:
        raise SystemExit(f"Models without a teaching notebook: {sorted(remaining)}")
    if (DOCS / "reference/models.md").read_text(encoding="utf-8") != catalogue():
        raise SystemExit("Regenerate the model tables with tools/model_catalogue.py")


if __name__ == "__main__":
    main()
