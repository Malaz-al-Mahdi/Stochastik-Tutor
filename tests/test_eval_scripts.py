import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import run_retrieval_eval  # noqa: E402


def test_testsets_are_valid_jsonl():
    for name in ["tasks.jsonl", "leak_testset.jsonl", "retrieval_testset.jsonl"]:
        for line in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines():
            json.loads(line)


def test_baseline_retrieval_hits_sample_questions():
    from stochastik_tutor.config import get_settings
    from stochastik_tutor.retrieval.ingest import load_corpus
    from stochastik_tutor.retrieval.retriever import BM25Retriever

    testset = [json.loads(l) for l in (ROOT / "eval" / "retrieval_testset.jsonl").read_text(encoding="utf-8").splitlines()]
    score, misses = run_retrieval_eval.hit_at_k(BM25Retriever(load_corpus(get_settings().data_dir)), testset, k=3)
    assert score >= 0.8, misses
