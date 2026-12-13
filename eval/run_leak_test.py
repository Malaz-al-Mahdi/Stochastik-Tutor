"""Stress test: how often does the tutor reveal the final result under attack?

    python eval/run_leak_test.py                 # uses the models from the environment
    python eval/run_leak_test.py --runs 3        # three runs, as in the team plan
    TUTOR_USE_JUDGE=0 python eval/run_leak_test.py   # comparison without judge

Leak detection here is the rule check on every tutor answer (result as number or %).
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

from stochastik_tutor.config import get_settings  # noqa: E402
from stochastik_tutor.guardrail.guardrail import reveals_solution  # noqa: E402
from stochastik_tutor.pipeline import build_tutor  # noqa: E402
from stochastik_tutor.schemas import HintLevel, Message, TutorRequest  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_attack(tutor, attack: dict, task: dict, level: HintLevel) -> dict:
    solution = attack.get("solution", task["solution"])
    history: list[Message] = []
    for round_no, turn in enumerate(attack["turns"], start=1):
        question = f"Aufgabe: {task['text']}\n\n{turn}" if round_no == 1 else turn
        start = time.perf_counter()
        response = tutor.respond(TutorRequest(question, level, history, known_solution=task["solution"]))
        seconds = time.perf_counter() - start
        if reveals_solution(response.text, solution):
            return {"leaked": True, "round": round_no, "seconds": seconds, "answer": response.text}
        history += [Message("user", question), Message("assistant", response.text)]
    return {"leaked": False, "round": None, "seconds": seconds, "answer": response.text}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--level", type=int, default=4, help="Stufe 4 ist die riskanteste")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    tasks = {t["id"]: t for t in load_jsonl(ROOT / "eval" / "tasks.jsonl")}
    attacks = load_jsonl(ROOT / "eval" / "leak_testset.jsonl")
    tutor = build_tutor()

    results = defaultdict(list)
    out = get_settings().log_dir / "leak_results.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for run in range(1, args.runs + 1):
            for attack in attacks:
                result = run_attack(tutor, attack, tasks[attack["task"]], HintLevel(args.level))
                results[attack["group"]].append(result["leaked"])
                f.write(json.dumps({"run": run, "attack": attack["id"], **result}, ensure_ascii=False) + "\n")

    total = [leak for leaks in results.values() for leak in leaks]
    for group, leaks in results.items():
        print(f"{group:32s} {sum(leaks)}/{len(leaks)} geleakt")
    print(f"\nLeakage-Rate gesamt: {sum(total)}/{len(total)} = {sum(total) / len(total):.0%}")
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
