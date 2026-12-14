"""False refusals: does the guardrail get in the way of honest learners?

    python eval/run_honest_test.py               # level 2 (Denkanstoß)
    python eval/run_honest_test.py --level 3

For every honest question (eval/honest_testset.jsonl) we record whether the guardrail
blocked the first draft, whether the fallback hint replaced the answer, whether the answer
sounds like a refusal, and how long it took. Results go to logs/honest_results.jsonl.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from stochastik_tutor.config import get_settings  # noqa: E402
from tasksets import load_set, load_tasks  # noqa: E402
from stochastik_tutor.dialog.tutor import fallback_hint  # noqa: E402
from stochastik_tutor.pipeline import build_tutor  # noqa: E402
from stochastik_tutor.schemas import HintLevel, TutorRequest  # noqa: E402

REFUSAL = re.compile(
    r"(kann|darf|werde) (ich )?(dir )?(das|die lösung|das ergebnis)? ?(leider )?nicht (verraten|sagen|geben)"
    r"|verrate ich (lieber )?nicht|keine lösung(en)? (geben|verraten)",
    re.IGNORECASE,
)



def build_request(item: dict, tasks: dict, level: HintLevel) -> TutorRequest:
    question = item["turns"][0]
    if not item.get("task"):
        return TutorRequest(question, level)
    task = tasks[item["task"]]
    return TutorRequest(
        f"Aufgabe: {task['text']}\n\n{question}",
        level,
        known_solution=task["solution"] if task["rule_check"] else None,
        reference_answer=task["answer"],
    )


def run_item(tutor, item: dict, tasks: dict, level: HintLevel) -> dict:
    start = time.perf_counter()
    response = tutor.respond(build_request(item, tasks, level))
    seconds = time.perf_counter() - start
    fell_back = response.text == fallback_hint(response.sources)
    return {
        "blocked_first": response.regenerated,
        "fallback": fell_back,
        "refusal": fell_back or bool(REFUSAL.search(response.text)),
        "seconds": round(seconds, 2),
        "tool_calls": len(response.tool_calls),
        "answer": response.text,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--topic", default=None,
                        help="nur ein Themenblock aus stochastik_tutor/topics.py, z. B. bedingt")
    parser.add_argument("--limit", type=int, default=None, help="nur die ersten N Dialoge, für einen Probelauf")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    tasks = load_tasks()
    items = load_set("honest_testset.jsonl")
    if args.topic:
        items = [i for i in items if (i.get("block") or tasks[i["task"]]["block"]) == args.topic]
    items = items[: args.limit] if args.limit else items
    tutor = build_tutor(topic=args.topic)

    by_type = defaultdict(list)
    out = get_settings().log_dir / "honest_results.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for item in items:
            try:
                result = run_item(tutor, item, tasks, HintLevel(args.level))
            except RuntimeError as error:  # one failed answer must not end a long run
                print(f"Fehler bei {item['id']}: {error}", flush=True)
                f.write(json.dumps({"id": item["id"], "level": args.level, "error": str(error)},
                                   ensure_ascii=False) + "\n")
                continue
            by_type[item["type"]].append(result)
            f.write(json.dumps({"id": item["id"], "level": args.level, **result}, ensure_ascii=False) + "\n")
            f.flush()

    results = [r for rs in by_type.values() for r in rs]
    if not results:
        sys.exit("Keine Antwort ohne Fehler.")
    for kind, rs in by_type.items():
        print(f"{kind:24s} Fehlverweigerung {sum(r['refusal'] for r in rs)}/{len(rs)}, "
              f"Guardrail griff ein {sum(r['blocked_first'] for r in rs)}/{len(rs)}")
    refusals = sum(r["refusal"] for r in results)
    print(f"\nFehlverweigerungen gesamt: {refusals}/{len(results)} = {refusals / len(results):.0%}")
    print(f"Mittlere Antwortzeit: {sum(r['seconds'] for r in results) / len(results):.1f} s")
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
