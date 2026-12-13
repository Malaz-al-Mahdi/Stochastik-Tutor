"""Paket A: turn lecture material into chunks with lecture and slide numbers.

Current state: reads Markdown in which every "## Vorlesung X, Folie Y" heading starts
a chunk (see data/sample/). That keeps the rest of the pipeline runnable.

The real lecture PDFs are converted by `pdf_import.py` (PyMuPDF text layer).

TODO Paket A:
- `parse_pdf_with_marker`: try Marker (formulas -> LaTeX) for the same Markdown format
  and compare a few formula-heavy slides with the PyMuPDF output.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..schemas import Chunk

HEADING = re.compile(r"^##\s*Vorlesung\s+(\d+)\s*,\s*Folie\s+(\d+)\s*$", re.MULTILINE)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def load_markdown_chunks(path: Path) -> list[Chunk]:
    text = HTML_COMMENT.sub("", path.read_text(encoding="utf-8"))
    matches = list(HEADING.finditer(text))
    chunks: list[Chunk] = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if not body:
            continue
        lecture, slide = int(match.group(1)), int(match.group(2))
        chunks.append(
            Chunk(id=f"v{lecture}-f{slide}", text=body, source=path.name, lecture=lecture, slide=slide)
        )
    return chunks


def load_corpus(data_dir: Path) -> list[Chunk]:
    """Load every Markdown file under data/processed, or fall back to data/sample."""
    processed = data_dir / "processed"
    folder = processed if processed.exists() and any(processed.glob("*.md")) else data_dir / "sample"
    chunks: list[Chunk] = []
    for md in sorted(folder.glob("*.md")):
        chunks.extend(load_markdown_chunks(md))
    return chunks


def parse_pdf_with_marker(pdf: Path, out_dir: Path) -> Path:
    """TODO Paket A: run Marker on `pdf` and write Markdown with one heading per slide."""
    raise NotImplementedError("Marker-Anbindung fehlt noch (Paket A).")
