"""Release candidates must agree across Cargo, Python, the tag and release assets."""

import subprocess
from pathlib import Path

import pytest

from tools.release import (
    ROOT,
    check_distributions,
    check_version,
    prepare,
    python_version,
    release_notes,
)


def test_checked_in_release() -> None:
    version = check_version(ROOT, None)
    assert release_notes((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
    with pytest.raises(ValueError, match="Expected tag"):
        check_version(ROOT, f"v{version}-other")


@pytest.mark.parametrize(
    ("cargo", "python"),
    [
        ("1.2.3", "1.2.3"),
        ("1.2.3-alpha.1", "1.2.3a1"),
        ("1.2.3-beta.2", "1.2.3b2"),
        ("1.2.3-rc.3", "1.2.3rc3"),
    ],
)
def test_python_version(cargo: str, python: str) -> None:
    assert python_version(cargo) == python


def test_release_highlights() -> None:
    changelog = "## Unreleased\nLater\n## 0.2.0\nNow\n### Fixes\nTwo\n## 0.1.0\nEarlier"
    assert release_notes(changelog, "0.2.0") == "Now\n### Fixes\nTwo"
    for invalid in (changelog * 2, "## 0.2.0\n\n## 0.1.0\nEarlier", "## 0.2.0rc1\nPreview"):
        with pytest.raises(ValueError, match="nonempty"):
            release_notes(invalid, "0.2.0")


def test_prepare_candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "Cargo.toml"
    manifest.write_text('[workspace.package]\nversion = "0.1.0"\n')
    source = tmp_path / "src/zukunft/__init__.py"
    source.parent.mkdir(parents=True)
    source.write_text('    __version__ = "0.1.0"\n')
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text("## Unreleased\nNew\n## 0.1.0\nInitial")
    lock = tmp_path / "Cargo.lock"
    lock.write_text(
        "".join(
            f'[[package]]\nname = "zukunft-{name}"\nversion = "0.1.0"\n'
            for name in ("core", "plugin")
        )
    )

    def update(args, cwd, check):
        assert args == ["cargo", "update", "--workspace"] and cwd == tmp_path and check
        lock.write_text(lock.read_text().replace("0.1.0", "0.2.0-rc.1"))

    monkeypatch.setattr(subprocess, "run", update)
    prepare(tmp_path, "0.2.0-rc.1")
    assert check_version(tmp_path, "v0.2.0rc1") == "0.2.0rc1"
    assert changelog.read_text() == "## 0.2.0rc1\nNew\n## 0.1.0\nInitial"
    with pytest.raises(ValueError, match="Unreleased"):
        prepare(tmp_path, "0.2.0")
    source.write_text('    __version__ = "0.1.0"\n')
    with pytest.raises(ValueError, match="fallback"):
        check_version(tmp_path, None)


def test_distribution_set(tmp_path: Path) -> None:
    for platform in (
        "manylinux2014_x86_64.manylinux_2_17_x86_64",
        "manylinux_2_17_aarch64",
        "musllinux_1_2_x86_64",
        "musllinux_1_2_aarch64",
        "macosx_10_12_x86_64",
        "macosx_11_0_arm64",
        "win_amd64",
    ):
        (tmp_path / f"zukunft-0.1.0-cp313-abi3-{platform}.whl").touch()
    with pytest.raises(ValueError, match="Missing"):
        check_distributions(tmp_path, "0.1.0")
    (tmp_path / "zukunft-0.1.0.tar.gz").touch()
    check_distributions(tmp_path, "0.1.0")
    extra = tmp_path / "zukunft-0.1.0-cp313-abi3-macosx_12_0_arm64.whl"
    extra.touch()
    with pytest.raises(ValueError, match="Expected one"):
        check_distributions(tmp_path, "0.1.0")
    extra.rename(tmp_path / "old.tar.gz")
    with pytest.raises(ValueError, match="Unexpected"):
        check_distributions(tmp_path, "0.1.0")
    windows = tmp_path / "zukunft-0.1.0-cp313-abi3-win_amd64.whl"
    windows.rename(tmp_path / windows.name.replace("0.1.0", "0.1.1"))
    with pytest.raises(ValueError, match="win_amd64"):
        check_distributions(tmp_path, "0.1.0")
