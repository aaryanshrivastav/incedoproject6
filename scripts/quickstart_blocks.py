"""Extract the README's quickstart code blocks (7.4, D-160).

A block is a fenced code block whose info string is exactly ``bash quickstart``::

    ```bash quickstart
    docker compose up -d
    ```

Untagged ``bash`` blocks are documentation, not part of the verified path. ``verify_quickstart.sh``
writes each block to ``block-NN.sh`` with this module and runs them in order in a fresh clone.

    uv run python scripts/quickstart_blocks.py README.md --out /tmp/blocks
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

TAG = "bash quickstart"
_FENCE = re.compile(r"^(?P<indent> {0,3})(?P<fence>`{3,}|~{3,})\s*(?P<info>[^`]*?)\s*$")


class QuickstartError(ValueError):
    """The README has no quickstart block, or a tagged block is never closed."""


@dataclass(frozen=True)
class Block:
    """One tagged block: its 1-based position, the README line it starts on, and its code."""

    index: int
    line: int
    code: str


def extract_blocks(markdown: str) -> list[Block]:
    """Every ``bash quickstart`` block in ``markdown``, in order.

    Raises:
        QuickstartError: a tagged block has no closing fence, or there is no tagged block at all.
    """
    blocks: list[Block] = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        match = _FENCE.match(lines[i])
        if match is None:
            i += 1
            continue
        fence = match["fence"]
        info = " ".join(match["info"].split())
        start = i
        body: list[str] = []
        i += 1
        closed = False
        while i < len(lines):
            close = _FENCE.match(lines[i])
            if (
                close
                and close["fence"][0] == fence[0]
                and len(close["fence"]) >= len(fence)
                and not close["info"]
            ):
                closed = True
                break
            body.append(lines[i])
            i += 1
        if info == TAG:
            if not closed:
                raise QuickstartError(f"quickstart block at line {start + 1} is never closed")
            blocks.append(Block(len(blocks) + 1, start + 1, "\n".join(body) + "\n"))
        i += 1
    if not blocks:
        raise QuickstartError(f"no '{TAG}' code block found")
    return blocks


def write_blocks(blocks: list[Block], out: Path) -> list[Path]:
    """Write ``block-NN.sh`` files (LF line endings) and return their paths."""
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for block in blocks:
        path = out / f"block-{block.index:02d}.sh"
        path.write_bytes(block.code.encode("utf-8"))
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readme", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        blocks = extract_blocks(args.readme.read_text(encoding="utf-8"))
    except QuickstartError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in write_blocks(blocks, args.out):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
