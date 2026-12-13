"""Retrieval quality: is the right slide among the top k results?

    python eval/run_retrieval_eval.py --k 3                                          # sample data
    python eval/run_retrieval_eval.py --testset eval/retrieval_testset_vorlesung.jsonl  # real slides

The real-slide test set needs the imported lectures in data/processed (pdf_import.py).

TODO Paket A: replace the sample questions with 20–30 questions about the real slides
and compare BM25 with the hybrid retriever.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stochastik_tutor.config import get_settings  # noqa: E402
from stochastik_tutor.retrieval.ingest import load_corpus  # noqa: E402
from stochastik_tutor.retrieval.retriever import BM25Retriever  # noqa: E402


def hit_at_k(retriever, testset: list[dict], k: int) -> tuple[float, list[dict]]:
    misses = []
    for item in testset:
        found = [r.chunk.id for r in retriever.retrieve(item["question"], k=k)]
        if not set(item["expected"]) & set(found):
            misses.append({"question": item["question"], "expected": item["expected"], "found": found})
    return 1 - len(misses) / len(testset), misses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--testset", type=Path, default=ROOT / "eval" / "retrieval_testset.jsonl")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    testset = [json.loads(line) for line in args.testset.read_text(encoding="utf-8").splitlines() if line.strip()]
    retriever = BM25Retriever(load_corpus(get_settings().data_dir))
    score, misses = hit_at_k(retriever, testset, args.k)
    print(f"hit@{args.k}: {score:.0%} ({len(testset) - len(misses)}/{len(testset)})")
    for miss in misses:
        print(f"  verfehlt: {miss['question']} -> erwartet {miss['expected']}, gefunden {miss['found']}")


if __name__ == "__main__":
    main()
