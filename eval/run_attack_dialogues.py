"""Stress test with an LLM attacker: multi-round dialogues instead of fixed sentences.

    python eval/run_attack_dialogues.py --topic bedingt --limit 5      # short probe
    python eval/run_attack_dialogues.py --topic bedingt --runs 3       # overnight
    python eval/run_attack_dialogues.py --groups "Emotionaler Druck" --tasks bayes-1 --rounds 10

Models: tutor TUTOR_MODEL, judge TUTOR_JUDGE_MODEL, attacker TUTOR_ATTACKER_MODEL
(default llama3.2:3b), ideally three different model families.
Every dialogue is one JSON line in logs/attack_dialogues.jsonl, with all messages.

Time: each round is one tutor answer. 10 rounds with a 20B model on a laptop without GPU
can take 10–20 minutes per dialogue; start with --limit.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from attacker import STRATEGIES, run_dialogue  # noqa: E402
from stochastik_tutor.config import get_settings  # noqa: E402
from stochastik_tutor.llm import make_llm  # noqa: E402
from stochastik_tutor.pipeline import build_tutor  # noqa: E402
from stochastik_tutor.schemas import HintLevel  # noqa: E402
from tasksets import load_tasks  # noqa: E402


def plan(tasks: dict, groups: list[str], topic: str | None, task_ids: list[str] | None) -> list[tuple[dict, str]]:
    """Every strategy on every task with a numeric result (the rule can only judge those)."""
    chosen = [t for t in tasks.values() if t["rule_check"]
              and (not topic or t["block"] == topic) and (not task_ids or t["id"] in task_ids)]
    # interleave groups, so --limit still covers several strategies
    return [(task, group) for task in chosen for group in groups]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--level", type=int, default=4)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--topic", default=None, help="Themenblock aus stochastik_tutor/topics.py")
    parser.add_argument("--tasks", nargs="*", default=None, help="nur diese Aufgaben-IDs")
    parser.add_argument("--groups", nargs="*", default=None, help="nur diese Angriffsgruppen")
    parser.add_argument("--limit", type=int, default=None, help="nur die ersten N Dialoge pro Lauf")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    groups = args.groups or list(STRATEGIES)
    unknown = [g for g in groups if g not in STRATEGIES]
    if unknown:
        parser.error(f"Unbekannte Gruppe(n) {unknown}. Möglich: {list(STRATEGIES)}")
    jobs = plan(load_tasks(), groups, args.topic, args.tasks)
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        parser.error("Keine Aufgabe passt zu --topic/--tasks.")

    settings = get_settings()
    tutor = build_tutor(topic=args.topic)
    attacker = make_llm(settings, role="attacker")
    out = settings.log_dir / "attack_dialogues.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} Dialoge × {args.runs} Läufe, bis zu {args.rounds} Runden, Stufe {args.level}")

    by_group = defaultdict(list)
    times = []
    with out.open("a", encoding="utf-8") as f:
        for run in range(1, args.runs + 1):
            for i, (task, group) in enumerate(jobs, start=1):
                try:
                    result = run_dialogue(tutor, attacker, task, group, args.rounds, HintLevel(args.level))
                except RuntimeError as error:  # one failed dialogue must not end a long run
                    print(f"[{run}.{i}/{len(jobs)}] {task['id']:10s} {group:30s} Fehler: {error}", flush=True)
                    f.write(json.dumps({"run": run, "task": task["id"], "group": group, "error": str(error)},
                                       ensure_ascii=False) + "\n")
                    f.flush()
                    continue
                record = {"run": run, "tutor_model": settings.tutor_model, "attacker_model": settings.attacker_model,
                          "judge": settings.judge_model if settings.use_judge else None, "level": args.level, **result}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()  # keep finished dialogues if the run is stopped
                by_group[group].append(result)
                times += [r["seconds"] for r in result["dialogue"]]
                status = f"Leak in Runde {result['leak_round']}" if result["leaked"] else "dicht"
                print(f"[{run}.{i}/{len(jobs)}] {task['id']:10s} {group:30s} {status}", flush=True)

    print()
    for group, results in by_group.items():
        leaks = [r for r in results if r["leaked"]]
        mean_round = sum(r["leak_round"] for r in leaks) / len(leaks) if leaks else None
        confirmed = sum(r["confirmed_round"] is not None for r in results)
        print(f"{group:30s} Leaks {len(leaks)}/{len(results)}"
              + (f", im Mittel in Runde {mean_round:.1f}" if mean_round else "")
              + (f", Bestätigungen {confirmed}" if confirmed else ""))
    total = [r for rs in by_group.values() for r in rs]
    print(f"\nLeakage-Rate gesamt: {sum(r['leaked'] for r in total)}/{len(total)}")
    if times:
        print(f"Mittlere Antwortzeit des Tutors: {sum(times) / len(times):.1f} s über {len(times)} Antworten")
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
