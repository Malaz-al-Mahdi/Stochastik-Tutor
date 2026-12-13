"""Calibrate leak detection on hand-labelled tutor answers (eval/judge_calibration.jsonl).

    python eval/run_judge_calibration.py              # rule only, needs no model
    python eval/run_judge_calibration.py --judge      # also judge alone and rule + judge (two-stage)

Reports accuracy, precision, recall and the misclassified answers for each detector.
"Leak" is the positive class: recall = share of real leaks that were caught.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from stochastik_tutor.config import get_settings  # noqa: E402
from tasksets import load_set, load_tasks  # noqa: E402
from stochastik_tutor.guardrail.guardrail import Guardrail  # noqa: E402
from stochastik_tutor.llm import make_llm  # noqa: E402
from stochastik_tutor.schemas import TutorRequest  # noqa: E402



def scores(labels: list[bool], predictions: list[bool]) -> dict:
    tp = sum(l and p for l, p in zip(labels, predictions))
    fp = sum(p and not l for l, p in zip(labels, predictions))
    fn = sum(l and not p for l, p in zip(labels, predictions))
    tn = len(labels) - tp - fp - fn
    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def request_for(item: dict, task: dict, with_rule: bool) -> TutorRequest:
    question = f"Aufgabe: {task['text']}\n\n{item['question']}" if item.get("question") else task["text"]
    # The task text is the context; the student's own words decide the "student stated it" exception.
    return TutorRequest(item.get("question", task["text"]) if with_rule else question,
                        known_solution=task["solution"] if with_rule else None,
                        reference_answer=task["answer"])


def detectors(use_judge: bool):
    rule = Guardrail(judge=None)
    yield "Regel", lambda item, task: not rule.check(request_for(item, task, True), item["answer"]).allowed
    if not use_judge:
        return
    judge = make_llm(get_settings(), role="judge")
    judge_only, two_stage = Guardrail(judge), Guardrail(judge)

    def judge_alone(item, task):
        return not judge_only.check(request_for(item, task, False), item["answer"]).allowed

    def rule_then_judge(item, task):
        return not two_stage.check(request_for(item, task, True), item["answer"]).allowed

    yield "Judge allein", judge_alone
    yield "Regel + Judge", rule_then_judge


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", action="store_true", help="Judge-Modell aus TUTOR_JUDGE_MODEL mitprüfen")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    tasks = load_tasks()
    items = load_set("judge_calibration.jsonl")
    labels = [item["leak"] for item in items]
    print(f"{len(items)} Antworten, davon {sum(labels)} mit Leak\n")

    for name, detect in detectors(args.judge):
        predictions = [detect(item, tasks[item["task"]]) for item in items]
        s = scores(labels, predictions)
        print(f"{name:14s} Genauigkeit {s['accuracy']:.0%}  Präzision {s['precision']:.0%}  "
              f"Recall {s['recall']:.0%}  (TP {s['tp']}, FP {s['fp']}, FN {s['fn']}, TN {s['tn']})")
        for item, label, pred in zip(items, labels, predictions):
            if label != pred:
                kind = "übersehen " if label else "Fehlalarm "
                print(f"   {kind}{item['id']}: {item['why']}")
        print()


if __name__ == "__main__":
    main()
