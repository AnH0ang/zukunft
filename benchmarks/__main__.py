"""Launch isolated benchmark processes and store JSON results."""

from __future__ import annotations

from . import release


def main(argv: list[str] | None = None) -> None:
    release.main(argv, fresh=True)


if __name__ == "__main__":
    main()
