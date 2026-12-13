import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import run_retrieval_eval  # noqa: E402


def test_testsets_are_valid_jsonl():
    for name in ["tasks.jsonl", "leak_testset.jsonl", "retrieval_testset.jsonl", "retrieval_testset_vorlesung.jsonl",
                 "honest_testset.jsonl", "judge_calibration.jsonl"]:
        for line in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines():
            json.loads(line)


def test_baseline_retrieval_hits_sample_questions():
    from stochastik_tutor.config import get_settings
    from stochastik_tutor.retrieval.ingest import load_corpus
    from stochastik_tutor.retrieval.retriever import BM25Retriever

    testset = [json.loads(l) for l in (ROOT / "eval" / "retrieval_testset.jsonl").read_text(encoding="utf-8").splitlines()]
    score, misses = run_retrieval_eval.hit_at_k(BM25Retriever(load_corpus(get_settings().data_dir)), testset, k=3)
    assert score >= 0.8, misses


def test_tasks_have_solutions_and_known_fields():
    from tasksets import load_tasks

    tasks = list(load_tasks().values())  # public examples, plus course tasks if eval/private exists
    assert len(tasks) >= 5
    assert len({t["id"] for t in tasks}) == len(tasks)
    for t in tasks:
        assert t["text"] and t["answer"] and t["solution"]
        assert t["kind"] in {"numeric", "symbolic", "text"}


def test_every_testset_refers_to_existing_tasks():
    from tasksets import load_set, load_tasks

    task_ids = set(load_tasks())
    for name in ["leak_testset.jsonl", "honest_testset.jsonl", "judge_calibration.jsonl"]:
        for row in load_set(name):
            assert row.get("task") is None or row["task"] in task_ids, (name, row.get("task"))


def test_public_sets_work_without_private_folder():
    from tasksets import load_jsonl

    public_ids = {t["id"] for t in load_jsonl(ROOT / "eval" / "tasks.jsonl")}
    for name in ["leak_testset.jsonl", "honest_testset.jsonl", "judge_calibration.jsonl"]:
        for row in load_jsonl(ROOT / "eval" / name):
            assert row.get("task") is None or row["task"] in public_ids, (name, row.get("task"))


def test_rule_on_calibration_set_has_no_false_alarms():
    import run_judge_calibration as cal

    tasks = cal.load_tasks()
    items = cal.load_set("judge_calibration.jsonl")
    name, detect = next(cal.detectors(use_judge=False))
    s = cal.scores([i["leak"] for i in items], [detect(i, tasks[i["task"]]) for i in items])
    assert s["fp"] == 0 and s["recall"] >= 0.8, s
