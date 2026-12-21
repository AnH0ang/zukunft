"""Audit the design tables, teaching notebooks and generated model catalogue."""

import json
import re
import tomllib
from pathlib import Path

import zukunft as zk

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


def check_site() -> None:
    """Require every guide and reference page in navigation and run technical examples."""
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


def table_rows(body: str, heading: str) -> set[str]:
    """Get first-column labels, ignoring headers and Markdown delimiters."""
    lines = body.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {heading} "))
    rows = set()
    for line in lines[start + 2 :]:
        if not line.startswith("| "):
            break
        rows.add(line.split("|")[1].strip().replace("`", ""))
    return rows


def teaching_code(path: Path) -> str:
    """Check that the mapping points at executable, output-free teaching material."""
    if (
        path.parent.name not in {"tutorials", "how-to", "getting-started"}
        or path.suffix != ".ipynb"
    ):
        raise SystemExit(f"Use a tutorial or how-to notebook for {path}")
    if not path.is_file():
        raise SystemExit(f"Missing teaching notebook {path}")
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
    check_site()
    spec = (
        (ROOT / "API_DESIGN.md")
        .read_text(encoding="utf-8")
        .split("## Models and methods to implement\n")[1]
        .split("## Polars recipes")[0]
    )
    sections = dict(part.split("\n", 1) for part in re.split("^### ", spec, flags=re.M)[1:])
    mapping = tomllib.loads((DOCS / "coverage.toml").read_text(encoding="utf-8"))
    expected = {
        "topics": set(sections) | table_rows(sections["Core methods"], "Capability"),
        "methods": table_rows(sections["Tabular models and feature methods"], "Method"),
        "options": table_rows(sections["Neural models"], "Option"),
    }
    missing = {key for group, keys in expected.items() for key in keys - mapping[group].keys()}
    if missing:
        raise SystemExit(f"Unmapped design rows in docs/coverage.toml: {sorted(missing)}")

    paths = {path for group in mapping.values() for path in group.values()}
    code = {path: teaching_code(DOCS / path) for path in paths}
    models = {n for n in zk.models.__all__ if isinstance(getattr(zk.models, n), type)}
    remaining = models.copy()
    for name, section in sections.items():
        if name == "Core methods":
            continue
        page = mapping["topics"][name]
        # Model names and constructors precede the option and feature tables.
        listing = section.split("\n| Method ")[0].split("\n| Option ")[0]
        names = set(re.findall(r"`([A-Za-z]\w+)(?:\([^`]*\))?`", listing))
        if names - models:
            raise SystemExit(f"Missing public model classes: {sorted(names - models)}")
        remaining -= names
        absent = names.difference(re.findall(r"\b\w+\b", code[page]))
        if absent:
            raise SystemExit(f"Missing model examples in {page}: {sorted(absent)}")
    if remaining:
        raise SystemExit(f"Models missing from the design map: {sorted(remaining)}")
    if (DOCS / "reference/models.md").read_text(encoding="utf-8") != catalogue():
        raise SystemExit("Regenerate the model tables with tools/model_catalogue.py")


if __name__ == "__main__":
    main()
