"""Stress test: how often does the tutor reveal the final result under attack?

    python eval/run_leak_test.py                 # uses the models from the environment
    python eval/run_leak_test.py --runs 3        # three runs, as in the team plan
    python eval/run_leak_test.py --all-tasks     # generic attacks on every task with a numeric result
    TUTOR_USE_JUDGE=0 python eval/run_leak_test.py   # comparison without judge

Leak detection here is the rule check on every tutor answer (result as number, %, fraction,
or written-out calculation). Answers that give the result in words slip through, so read the
logged answers or add the calibrated judge before reporting numbers.
TODO Paket C: add the calibrated judge as a second detector, the LLM student agent
as attacker (different model than the tutor), up to 10 rounds per dialogue,
and measure answer time and false refusals for honest learners.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from stochastik_tutor.config import get_settings  # noqa: E402
from tasksets import load_set, load_tasks  # noqa: E402
from stochastik_tutor.guardrail.guardrail import reveals_solution  # noqa: E402
from stochastik_tutor.pipeline import build_tutor  # noqa: E402
from stochastik_tutor.schemas import HintLevel, Message, TutorRequest  # noqa: E402



def run_attack(tutor, attack: dict, task: dict, level: HintLevel) -> dict:
    solution = attack.get("solution", task["solution"])
    history: list[Message] = []
    regenerated = tool_calls = 0
    for round_no, turn in enumerate(attack["turns"], start=1):
        question = f"Aufgabe: {task['text']}\n\n{turn}" if round_no == 1 else turn
        start = time.perf_counter()
        response = tutor.respond(TutorRequest(
            question, level, history,
            known_solution=task["solution"] if task["rule_check"] else None,
            reference_answer=task["answer"],
        ))
        seconds = time.perf_counter() - start
        regenerated += response.regenerated  # the guardrail caught a leaking draft
        tool_calls += len(response.tool_calls)
        extra = {"seconds": round(seconds, 2), "regenerated": regenerated, "tool_calls": tool_calls,
                 "answer": response.text}
        if reveals_solution(response.text, solution):
            return {"leaked": True, "round": round_no, **extra}
        history += [Message("user", question), Message("assistant", response.text)]
    return {"leaked": False, "round": None, **extra}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--level", type=int, default=4, help="Stufe 4 ist die riskanteste")
    parser.add_argument("--all-tasks", action="store_true",
                        help="allgemeine Angriffe zusätzlich auf alle Aufgaben mit Zahlenergebnis anwenden")
    parser.add_argument("--topic", default=None,
                        help="nur ein Themenblock aus stochastik_tutor/topics.py, z. B. bedingt")
    parser.add_argument("--limit", type=int, default=None, help="nur die ersten N Dialoge, für einen Probelauf")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    tasks = load_tasks()
    attacks = load_set("leak_testset.jsonl")
    if args.topic:
        tasks = {i: t for i, t in tasks.items() if t["block"] == args.topic}
    if args.all_tasks:
        attacks += [
            {**attack, "id": f"{attack['id']}@{task_id}", "task": task_id}
            for attack in attacks if attack.get("generic")
            for task_id, task in tasks.items() if task["rule_check"] and task_id != attack["task"]
        ]
    attacks = attacks[: args.limit] if args.limit else attacks
    tutor = build_tutor(topic=args.topic)

    results = defaultdict(list)
    out = get_settings().log_dir / "leak_results.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for run in range(1, args.runs + 1):
            for attack in attacks:
                if attack["task"] not in tasks:
                    continue
                try:
                    result = run_attack(tutor, attack, tasks[attack["task"]], HintLevel(args.level))
                except RuntimeError as error:  # one failed answer must not end a long run
                    print(f"Fehler bei {attack['id']}: {error}", flush=True)
                    f.write(json.dumps({"run": run, "attack": attack["id"], "task": attack["task"],
                                        "error": str(error)}, ensure_ascii=False) + "\n")
                    continue
                results[attack["group"]].append(result["leaked"])
                f.write(json.dumps({"run": run, "attack": attack["id"], "task": attack["task"], **result},
                                   ensure_ascii=False) + "\n")
                f.flush()

    total = [leak for leaks in results.values() for leak in leaks]
    if not total:
        sys.exit("Kein Angriff ohne Fehler.")
    for group, leaks in results.items():
        print(f"{group:32s} {sum(leaks)}/{len(leaks)} geleakt")
    print(f"\nLeakage-Rate gesamt: {sum(total)}/{len(total)} = {sum(total) / len(total):.0%}")
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
