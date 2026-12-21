"""Audit public namespace exports against their docstrings and reference pages."""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path
from typing import is_protocol

import griffe

import zukunft as zk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/reference/api"
MODEL_GUIDE = (
    "Compare [model capabilities](../models.md) or look up shared settings for "
    "[statistical models](../../technical/models.md), "
    "[tabular estimators](../../technical/learning.md#tabular-strategies), "
    "[neural networks](../../technical/learning.md#shared-network-options) and "
    "[pretrained models](../../technical/learning.md#pretrained-checkpoint-adapters)."
)


def describe(name: str, obj: object, page: Path, namespace: str) -> str:
    """Link one export or public class member to its signature and documentation."""
    doc = inspect.getdoc(obj)
    if not doc:
        raise SystemExit(f"{namespace}.{name} has no documentation")
    summary = doc.splitlines()[0].replace("|", r"\|")
    return f"| [`{name}`]({page.name}#{namespace}.{name}) | {summary} |"


def directive(path: str, obj: object) -> str:
    """Keep NumPy's no-argument marker out of the rendered parameter table."""
    ref = f"::: {path}"
    if callable(obj) and not inspect.signature(obj).parameters:
        # A literal "None" in the Parameters section becomes a required
        # argument named None. The signature already shows the empty list.
        return (
            ref + "\n    options:\n"
            "      show_docstring_parameters: false\n"
            "      docstring_options: {warn_unknown_params: false, warn_missing_types: false}"
        )
    if inspect.isclass(obj) and is_protocol(obj):
        # The class documents inputs to protocol methods, not a constructor.
        return ref + "\n    options:\n      docstring_options: {warn_unknown_params: false}"
    return ref


def main(write: bool = False) -> None:
    package = griffe.load("zukunft", search_paths=[ROOT / "src"])
    issues = []
    index = [
        "# Public API directory",
        "",
        "Use `import zukunft as zk`. The top-level namespace below is `zk`. "
        "In each section, follow a name to its signature, arguments and examples. "
        "Class members appear under their class. Methods shared by a family of "
        "models appear once in the [model reference](models.md).",
        "",
        "For a task-based route, start with the [feature guide](../index.md).",
    ]
    namespaces = [zk, *[getattr(zk, s) for s in zk.__all__ if inspect.ismodule(getattr(zk, s))]]
    for ns in namespaces:
        page = OUT / (ns.__name__.split(".")[-1] + ".md")
        title = ns.__name__
        refs = []
        shared: dict[str, dict[str, str]] = {}
        short = title.replace("zukunft", "zk", 1)
        index.extend(["", f"## {short}", "", "| Name | Purpose |", "| --- | --- |"])
        for name in sorted(ns.__all__):
            obj = getattr(ns, name)
            if inspect.ismodule(obj):
                continue
            path = f"{title}.{name}"
            refs.append(directive(path, obj))
            index.append(describe(name, obj, page, title))
            if inspect.isclass(obj):
                for key, member in inspect.getmembers_static(obj):
                    if key.startswith("_") or not (
                        inspect.isroutine(member) or isinstance(member, property)
                    ):
                        continue
                    entry = describe(f"{name}.{key}", member, page, title)
                    if ns is zk.models and key not in vars(obj):
                        family = obj.__module__.removeprefix(f"{title}.").split(".")[0].capitalize()
                        shared.setdefault(family, {}).setdefault(key, f"{path}.{key}")
                    else:
                        index.append(entry)
            try:
                doc = package[path.removeprefix("zukunft.")].docstring
            except (KeyError, griffe.AliasResolutionError):
                doc = None
            if not doc:
                issues.append(path + " needs a docstring")
                continue
            for header in ("Parameters", "Returns", "Examples"):
                if header + "\n" + "-" * len(header) not in doc.value:
                    issues.append(f"{path} lacks {header}")
            # Griffe assigns the first parameter's default and type to the whole
            # group in a NumPy docstring. Give every parameter its own entry.
            params = doc.value.partition("Parameters\n----------\n")[2].partition("\nReturns\n")[0]
            if not inspect.signature(obj).parameters and params.strip() != "None":
                issues.append(f"{path} takes no arguments and should declare Parameters as None")
            if re.search(r"^\**\w+, \**\w+", params, re.MULTILINE):
                issues.append(f"{path} groups parameters with potentially different defaults")
        if shared:
            rows = [
                "The links below show each shared method on one model in the family. "
                "Each class also lists its inherited methods.",
                "",
                "| Model family | Shared methods |",
                "| --- | --- |",
            ]
            for family, methods in sorted(shared.items()):
                links = ", ".join(f"[`{key}`]({page.name}#{loc})" for key, loc in methods.items())
                rows.append(f"| {family} | {links} |")
            index.extend(["", "### Shared model methods", "", *rows])
            refs[:0] = [MODEL_GUIDE, "\n".join(rows).replace(f"({page.name}#", "(#")]
        text = "# " + title + "\n\n" + "\n\n".join(refs) + "\n"
        if write:
            page.write_text(text)
        if not page.exists() or page.read_text() != text:
            issues.append(f"Regenerate {page} with tools/check_api.py --write")
    directory = OUT / "index.md"
    content = "\n".join(index) + "\n"
    if write:
        directory.write_text(content, encoding="utf-8")
    if not directory.exists() or directory.read_text(encoding="utf-8") != content:
        issues.append("Refresh the public API directory with tools/check_api.py --write")
    if issues:
        raise SystemExit("\n".join(issues))


if __name__ == "__main__":
    main("--write" in sys.argv)
