"""Check the candidate before building and the distribution set before publishing."""

import argparse
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = (
    r"manylinux[0-9_]+_x86_64",
    r"manylinux[0-9_]+_aarch64",
    r"musllinux_1_2_x86_64",
    r"musllinux_1_2_aarch64",
    r"macosx_\d+_\d+_x86_64",
    r"macosx_\d+_\d+_arm64",
    r"win_amd64",
)


def python_version(cargo: str) -> str:
    """Map Cargo prerelease identifiers to maturin's Python distribution spelling."""
    part = r"(?:0|[1-9][0-9]*)"
    match = re.fullmatch(rf"({part}\.{part}\.{part})(?:-(alpha|beta|rc)\.({part}))?", cargo)
    if not match:
        raise ValueError(f"Unsupported workspace version {cargo!r}")
    base, stage, number = match.groups()
    if not stage:
        return base
    suffix = {"alpha": "a", "beta": "b", "rc": "rc"}[stage]
    return f"{base}{suffix}{number}"


def check_version(root: Path, tag: str | None) -> str:
    workspace = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    cargo = workspace["workspace"]["package"]["version"]
    version = python_version(cargo)
    if tag is not None and tag != f"v{version}":
        raise ValueError(f"Expected tag v{version}, got {tag!r}")

    packages = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))["package"]
    locked = {p["name"]: p["version"] for p in packages if "source" not in p}
    for name in ("zukunft-core", "zukunft-plugin"):
        if locked.get(name) != cargo:
            raise ValueError(f"Update {name} in Cargo.lock to {cargo}")

    source = (root / "src/zukunft/__init__.py").read_text(encoding="utf-8")
    if f'    __version__ = "{version}"' not in source.splitlines():
        raise ValueError(f"Update the source-only __version__ fallback to {version}")
    return version


def release_notes(changelog: str, version: str) -> str:
    """Extract this version's highlights without previous releases or Unreleased."""
    sections = re.split(r"^## (.+)$", changelog, flags=re.MULTILINE)
    notes = [
        body.strip() for title, body in zip(sections[1::2], sections[2::2]) if title == version
    ]
    if len(notes) != 1 or not notes[0]:
        raise ValueError(f"Expected one nonempty '## {version}' section in CHANGELOG.md")
    return notes[0]


def prepare(root: Path, cargo: str) -> None:
    """Turn reviewed Unreleased highlights into a local release candidate."""
    previous = check_version(root, None)
    version = python_version(cargo)
    changelog = root / "CHANGELOG.md"
    notes = changelog.read_text(encoding="utf-8")
    release_notes(notes, "Unreleased")
    notes = notes.replace("## Unreleased\n", f"## {version}\n", 1)
    release_notes(notes, version)

    manifest = root / "Cargo.toml"
    source = root / "src/zukunft/__init__.py"
    original = manifest.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(?m)^\[workspace\.package\]\nversion = "[^"]+"',
        f'[workspace.package]\nversion = "{cargo}"',
        original,
    )
    if count != 1:
        raise ValueError("Could not locate the workspace version in Cargo.toml")
    manifest.write_text(updated, encoding="utf-8")
    try:
        subprocess.run(["cargo", "update", "--workspace"], cwd=root, check=True)
    except (OSError, subprocess.CalledProcessError):
        manifest.write_text(original, encoding="utf-8")
        raise
    fallback = source.read_text(encoding="utf-8").replace(
        f'__version__ = "{previous}"', f'__version__ = "{version}"'
    )
    source.write_text(fallback, encoding="utf-8")
    changelog.write_text(notes, encoding="utf-8")


def check_distributions(dist: Path, version: str) -> None:
    remaining = {path.name for path in dist.iterdir()}
    sdist = f"zukunft-{version}.tar.gz"
    if not (dist / sdist).is_file():
        raise ValueError(f"Missing {sdist}")
    remaining.remove(sdist)
    for platform in PLATFORMS:
        # A manylinux wheel can advertise several compatible platform tags.
        pattern = rf"zukunft-{re.escape(version)}-cp313-abi3-{platform}(?:\.{platform})*\.whl"
        matches = [name for name in remaining if re.fullmatch(pattern, name)]
        if len(matches) != 1 or not (dist / matches[0]).is_file():
            raise ValueError(f"Expected one {version} wheel for {platform}, found {matches}")
        remaining.remove(matches[0])
    if remaining:
        raise ValueError(f"Unexpected distributions: {sorted(remaining)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tag", help="require the given v-prefixed Python version")
    mode.add_argument("--prepare", metavar="VERSION", help="bump to a new Cargo version locally")
    parser.add_argument("--dist", type=Path)
    parser.add_argument("--notes", type=Path)
    args = parser.parse_args()
    if args.prepare is not None:
        prepare(ROOT, args.prepare)
    version = check_version(ROOT, args.tag)
    highlights = release_notes((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
    if args.dist:
        check_distributions(args.dist, version)
    if args.notes:
        args.notes.write_text(f"## Highlights\n\n{highlights}\n\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from error
