"""Paket A: import the lecture PDFs (LaTeX beamer slides) into the chunk Markdown format.

    python -m stochastik_tutor.retrieval.pdf_import            # data/raw/vorlesungen -> data/processed

One chunk per slide, with the slide number from the footer ("8 / 14"), so citations
match what students see. Overlay pages (same slide number, revealed step by step)
are merged by keeping the most complete page.

Limits of this baseline (PyMuPDF text layer):
- Fractions and exponents lose their layout: P(A|B)P(B) / P(A) comes out over several
  lines, B^c becomes "Bc". TODO Paket A: compare with Marker (formulas -> LaTeX).
- Worked examples are often only announced on the slide ("(Beispiel 2.8 ...)") and were
  done on the board, so they are not in the material.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
UMLAUT = re.compile(r"¨\s?([aouAOU])")
FOOTER = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$", re.MULTILINE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
LECTURE_NO = re.compile(r"(\d+)")
MIN_CHARS = 40
# Big delimiters from TeX's math extension font arrive as control characters.
DELIMITERS = str.maketrans({"\x00": "(", "\x01": ")", "\x10": "(", "\x11": ")", "\x12": "(", "\x13": ")",
                            "\x02": "[", "\x03": "]", "\x14": "[", "\x15": "]"})
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_text(text: str) -> str:
    """Fix beamer extraction artefacts: split umlauts, ligatures, bullets, e-mail addresses."""
    text = CONTROL.sub("", text.translate(DELIMITERS))  # other symbols (e.g. tree arrows) are dropped
    text = UMLAUT.sub(lambda m: unicodedata.normalize("NFC", m.group(1) + "\u0308"), text)
    for ligature, replacement in LIGATURES.items():
        text = text.replace(ligature, replacement)
    text = text.replace("▶", "- ")
    text = EMAIL.sub("[E-Mail]", text)  # no personal contact data in prompts
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +\n", "\n", text)
    text = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_slides(pdf: Path) -> list[tuple[int, str]]:
    """Return (slide number, cleaned text) per slide, overlays merged."""
    import pymupdf

    slides: dict[int, str] = {}
    with pymupdf.open(pdf) as doc:
        for index, page in enumerate(doc, start=1):
            raw = page.get_text()
            footer = list(FOOTER.finditer(raw))
            if footer:  # only the last match is the page counter; "1 / 2" can also be maths
                last = footer[-1]
                number = int(last.group(1))
                raw = raw[:last.start()] + raw[last.end():]
            else:
                number = index
            text = clean_text(raw)
            if len(text) < MIN_CHARS:
                continue
            if len(text) >= len(slides.get(number, "")):  # later overlay pages are more complete
                slides[number] = text
    return sorted(slides.items())


def lecture_number(pdf: Path) -> int:
    match = LECTURE_NO.search(pdf.stem)
    if not match:
        raise ValueError(f"Keine Vorlesungsnummer im Dateinamen: {pdf.name}")
    return int(match.group(1))


def to_markdown(lecture: int, slides: list[tuple[int, str]], source: str) -> str:
    parts = [f"<!-- Automatisch erzeugt aus {source} mit pdf_import.py. Nicht von Hand bearbeiten. -->"]
    parts += [f"## Vorlesung {lecture}, Folie {number}\n{text}" for number, text in slides]
    return "\n\n".join(parts) + "\n"


def convert_folder(raw_dir: Path, out_dir: Path) -> list[tuple[str, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for pdf in sorted(raw_dir.glob("*.pdf"), key=lecture_number):
        lecture = lecture_number(pdf)
        slides = extract_slides(pdf)
        (out_dir / f"vl{lecture:02d}.md").write_text(to_markdown(lecture, slides, pdf.name), encoding="utf-8")
        report.append((pdf.name, len(slides)))
    return report


def main() -> None:
    from ..config import get_settings

    data_dir = get_settings().data_dir
    parser = argparse.ArgumentParser(description="Vorlesungs-PDFs in Chunks umwandeln")
    parser.add_argument("--raw", type=Path, default=data_dir / "raw" / "vorlesungen")
    parser.add_argument("--out", type=Path, default=data_dir / "processed")
    args = parser.parse_args()

    report = convert_folder(args.raw, args.out)
    if not report:
        raise SystemExit(f"Keine PDFs in {args.raw} gefunden.")
    for name, count in report:
        print(f"{name:16s} {count:3d} Folien")
    print(f"\n{sum(c for _, c in report)} Folien aus {len(report)} Vorlesungen nach {args.out}")


if __name__ == "__main__":
    main()
