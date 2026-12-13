"""Topic blocks of the lecture, so the tutor can be limited to one part of the course.

Supervisor feedback (Zwischenstand): try the whole Stochastik material first. If answers get
too imprecise, restrict the tutor to one block, show that it works there, and name the rest
as future work. This module makes that a switch instead of a rewrite:

    TUTOR_TOPIC=bedingt streamlit run src/stochastik_tutor/app.py
    python eval/run_leak_test.py --topic bedingt

Lectures overlap at chapter borders, so some lectures belong to two blocks.
VL 23 is missing from the material.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import Chunk


@dataclass(frozen=True)
class Block:
    key: str
    title: str
    lectures: tuple[int, ...]


BLOCKS = [
    Block("grundlagen", "Wahrscheinlichkeitsräume und Laplace", (1, 2)),
    Block("bedingt", "Bedingte Wahrscheinlichkeit und Unabhängigkeit", (2, 3, 4, 5)),
    Block("diskret", "Zufallsvariablen und diskrete Verteilungen", (5, 6, 7, 8, 9)),
    Block("kenngroessen", "Erwartungswert, Varianz, Kovarianz", (9, 10, 11, 12, 13)),
    Block("stetig", "Dichten und stetige Verteilungen", (13, 14, 15, 16, 17, 18, 19)),
    Block("grenzwerte", "Ungleichungen und Grenzwertsätze", (15, 16, 17)),
    Block("statistik", "Schätzen, Regression, Konfidenzintervalle", (19, 20, 21, 22)),
    Block("tests", "Hypothesentests", (24, 25)),
    Block("markov", "Markov-Ketten und Simulation", (25, 26, 27, 28)),
]
BY_KEY = {block.key: block for block in BLOCKS}


def get_block(key: str | None) -> Block | None:
    """None or "" means the whole course."""
    if not key:
        return None
    if key not in BY_KEY:
        raise ValueError(f"Unbekannter Themenblock '{key}'. Möglich: {', '.join(BY_KEY)}")
    return BY_KEY[key]


def filter_chunks(chunks: list[Chunk], key: str | None) -> list[Chunk]:
    """Keep only slides of the block. Chunks without a lecture number (own notes) always stay."""
    block = get_block(key)
    if block is None:
        return chunks
    return [c for c in chunks if c.lecture is None or c.lecture in block.lectures]
