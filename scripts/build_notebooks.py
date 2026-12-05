#!/usr/bin/env python3
"""Convert ``# %%``-delimited Python scripts in ``notebooks/src`` to .ipynb.

Cells are delimited with Jupytext-style markers:

    # %% [markdown]
    # # Title
    # Body text.

    # %%
    print("code")

Usage
-----
    python scripts/build_notebooks.py            # build all
    python scripts/build_notebooks.py 02         # build only 02
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "notebooks" / "src"
OUT_DIR = REPO_ROOT / "notebooks"

CELL_RE = re.compile(r"^# %%(?P<md> \[markdown\])?(?P<title>.*)$")


def parse(source: str) -> list[tbf.NotebookNode]:
    cells: list[dict] = []
    current: dict | None = None

    for line in source.splitlines():
        match = CELL_RE.match(line)
        if match:
            if current is not None:
                cells.append(current)
            current = {
                "kind": "markdown" if match.group("md") else "code",
                "lines": [],
            }
        elif current is not None:
            current["lines"].append(line)

    if current is not None:
        cells.append(current)

    out = []
    for cell in cells:
        text = "\n".join(cell["lines"]).strip("\n")
        if cell["kind"] == "markdown":
            # Strip the leading "# " comment prefix from markdown lines.
            stripped = []
            for ln in text.splitlines():
                if ln.startswith("# "):
                    stripped.append(ln[2:])
                elif ln.startswith("#"):
                    stripped.append(ln[1:])
                else:
                    stripped.append(ln)
            text = "\n".join(stripped).strip("\n")
            if not text:
                continue
            out.append(nbf.v4.new_markdown_cell(text))
        else:
            if not text.strip():
                continue
            out.append(nbf.v4.new_code_cell(text))
    return out


def build(path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = parse(path.read_text())
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.13"},
    }
    dest = OUT_DIR / path.with_suffix(".ipynb").name
    nbf.write(nb, dest)
    return dest


def main() -> int:
    sources = sorted(SRC_DIR.glob("*.py"))
    if not sources:
        print(f"No sources found in {SRC_DIR}", file=sys.stderr)
        return 1

    only = sys.argv[1] if len(sys.argv) > 1 else None
    built = 0
    for src in sources:
        if only and only not in src.name:
            continue
        dest = build(src)
        nb = nbf.read(dest, as_version=4)
        n_code = sum(c.cell_type == "code" for c in nb.cells)
        n_md = sum(c.cell_type == "markdown" for c in nb.cells)
        print(f"  {dest.name:55s} {n_md:3d} md / {n_code:3d} code")
        built += 1
    print(f"Built {built} notebook(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
