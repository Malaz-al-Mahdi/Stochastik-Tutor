"""Paket A: find the slides that fit a question.

Current state: `BM25Retriever`, a keyword baseline in pure Python. It needs no
extra packages, so the whole pipeline and the tests run right away.

TODO Paket A:
- `HybridRetriever`: embeddings via Ollama (`embeddinggemma`, or `bge-m3` for longer chunks;
  endpoint POST /api/embed) stored in ChromaDB, plus this BM25, scores combined
  (e.g. reciprocal rank fusion). Same `retrieve` signature as below.
- Measure hit@k with eval/retrieval_testset.jsonl and compare with this baseline.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

from ..schemas import Chunk, RetrievedChunk

TOKEN = re.compile(r"[a-zäöüß0-9]+")
STOPWORDS = {
    "der", "die", "das", "und", "oder", "ist", "ein", "eine", "einen", "wie", "was", "wenn",
    "mit", "von", "zu", "im", "in", "den", "dem", "des", "ich", "man", "für", "auf", "bei",
    "nicht", "sich", "es", "dann", "da", "also", "kann", "muss", "hier", "aus",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]: ...


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("Keine Chunks geladen. Liegen Dateien in data/processed oder data/sample?")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        terms = tokenize(query)
        scored = []
        for chunk, doc, length in zip(self.chunks, self.docs, self.lengths):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf[t] * tf * (self.k1 + 1) / norm
            if score > 0:
                scored.append(RetrievedChunk(chunk=chunk, score=score))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]
