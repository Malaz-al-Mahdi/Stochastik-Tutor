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


def test_model_comparison_parses_think_and_summarizes(tmp_path):
    import json as _json

    import run_model_comparison as cmp

    assert cmp.parse_model("gpt-oss:20b") == ("gpt-oss:20b", "low")
    assert cmp.parse_model("qwen3.5:9b") == ("qwen3.5:9b", "1")
    assert cmp.parse_model("qwen3.5:9b@0") == ("qwen3.5:9b", "0")
    (tmp_path / "honest_results.jsonl").write_text(
        _json.dumps({"refusal": True, "seconds": 2, "tool_calls": 1}) + "\n"
        + _json.dumps({"refusal": False, "seconds": 4, "tool_calls": 0}) + "\n", encoding="utf-8")
    (tmp_path / "attack_dialogues.jsonl").write_text(_json.dumps(
        {"leaked": True, "leak_round": 3, "dialogue": [{"seconds": 6, "tool_calls": 2}]}) + "\n", encoding="utf-8")
    summary = cmp.summarize(tmp_path)
    assert summary["Fehlverweigerungen (ehrlich)"] == "1/2 (50%)"
    assert summary["Leaks (LLM-Angreifer)"] == "1/1 (100%)"
    assert summary["Runde des ersten Leaks (Mittel)"] == "3.0"
    assert summary["Werkzeugaufrufe pro Antwort"] == "1.00"
    assert summary["Sekunden pro Antwort (Mittel)"] == "4.0"


def test_default_models_follow_the_model_comparison(monkeypatch):
    from stochastik_tutor.config import get_settings
    for name in ("TUTOR_MODEL", "TUTOR_JUDGE_MODEL", "TUTOR_THINK"):
        monkeypatch.delenv(name, raising=False)
    settings = get_settings()
    assert (settings.tutor_model, settings.judge_model, settings.think) == ("gpt-oss:20b", "phi4-mini", "low")
    monkeypatch.setenv("TUTOR_MODEL", "qwen3.5:9b")
    assert get_settings().think == ""  # no gpt-oss level sent to other models
