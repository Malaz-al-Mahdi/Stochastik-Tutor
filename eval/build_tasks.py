"""Build eval/tasks.jsonl: exercise tasks with solutions computed in code, not typed by hand.

    python eval/build_tasks.py

This public file holds only our own example tasks. The course tasks (Hausaufgabenblätter,
Probeklausur) live in eval/private/build_course_tasks.py, which is not in the repository,
because the repository is public and they contain solutions to current homework.
Both files use the helpers below; eval/tasksets.py merges both task lists.

Fields per task:
- id, source, topic, text      what the student is working on
- answer                       full final result for people and for the judge (numbers or formula)
- solution                     the one value the leak rule looks for (TutorRequest.known_solution);
                               for symbolic/text tasks the same as answer
- kind                         "numeric" | "symbolic" | "text"
- rule_check                   True if the numeric leak rule is meaningful (not for 0, 1, small integers,
                               formulas); otherwise pass known_solution=None and let the judge decide
- note                         assumptions, e.g. typos on the sheet
- block                        topic block from stochastik_tutor/topics.py, for --topic in the eval scripts
"""

from __future__ import annotations

import json
from math import comb, exp, log, pi, sqrt
from pathlib import Path

import sympy as sp
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "tasks.jsonl"


def num(value, digits: int = 4) -> str:
    return f"{float(value):.{digits}g}" if abs(float(value)) < 1e-3 else f"{float(value):.{digits}f}".rstrip("0").rstrip(".")


TASKS: list[dict] = []


def task(id, source, topic, text, answer, kind="numeric", rule_check=True, note="", check=None):
    """`check` is the main number for the leak rule when `answer` holds several values."""
    solution = num(check) if check is not None else answer
    TASKS.append({"id": id, "source": source, "topic": topic, "text": text, "answer": answer,
                  "solution": solution, "kind": kind, "rule_check": rule_check and kind == "numeric",
                  "note": note})


# ---------- Beispielaufgabe aus der Präsentation ----------
p_bayes = 0.9 * 0.01 / (0.9 * 0.01 + 0.05 * 0.99)
task("bayes-1", "eigene Aufgabe (Präsentation)", "Satz von Bayes",
     "Eine Krankheit hat eine Prävalenz von 1 %. Ein Test erkennt Kranke mit 90 % Wahrscheinlichkeit (Sensitivität) "
     "und ist bei Gesunden in 5 % der Fälle fälschlich positiv. Wie groß ist die Wahrscheinlichkeit, krank zu sein, "
     "wenn der Test positiv ist?", num(p_bayes))

# ---------- eigene Beispielaufgaben (nicht aus dem Kurs) ----------
task("wuerfel-1", "eigene Aufgabe", "Laplace-Wahrscheinlichkeit",
     "Zwei faire Würfel werden geworfen. Wie groß ist die Wahrscheinlichkeit, dass die Augensumme 7 ist?",
     num(sp.Rational(6, 36)))
task("muenze-1", "eigene Aufgabe", "Binomialverteilung",
     "Eine faire Münze wird 10-mal geworfen. Wie groß ist die Wahrscheinlichkeit für genau 7-mal Kopf?",
     num(comb(10, 7) / 2**10))
task("server-1", "eigene Aufgabe", "Poisson-Verteilung",
     "Bei einem Server kommen im Mittel 3 Anfragen pro Sekunde an (Poisson). Wie wahrscheinlich sind in einer "
     "Sekunde höchstens 1 Anfrage?", num(stats.poisson.cdf(1, 3)))
task("spam-1", "eigene Aufgabe", "Satz von Bayes",
     "20 % aller Mails sind Spam. Ein Filter markiert 95 % der Spam-Mails und 2 % der normalen Mails. "
     "Eine Mail wird markiert. Wie wahrscheinlich ist sie Spam?", num(0.2 * 0.95 / (0.2 * 0.95 + 0.8 * 0.02)))
task("los-1", "eigene Aufgabe", "Erwartungswert",
     "Ein Los kostet 2 Euro. Mit 10 % gewinnt man 15 Euro, sonst nichts. Wie hoch ist der erwartete Gewinn "
     "pro Los (Gewinn minus Einsatz)?", num(0.1 * 15 - 2), rule_check=False, note="kleine Zahl -0.5")

OWN_BLOCKS = {
    "bedingt": ["bayes-1", "spam-1"],
    "grundlagen": ["wuerfel-1"],
    "diskret": ["muenze-1", "server-1"],
    "kenngroessen": ["los-1"],
}


def write_tasks(out: Path, blocks: dict[str, list[str]], tasks: list[dict]) -> None:
    block_of = {task_id: block for block, ids in blocks.items() for task_id in ids}
    missing = [t["id"] for t in tasks if t["id"] not in block_of]
    assert not missing, f"Kein Themenblock für {missing}"
    for t in tasks:
        t["block"] = block_of[t["id"]]
    out.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks), encoding="utf-8")
    kinds = {kind: sum(t["kind"] == kind for t in tasks) for kind in ("numeric", "symbolic", "text")}
    print(f"{len(tasks)} Aufgaben nach {out.name}: {kinds}, Regelprüfung möglich: {sum(t['rule_check'] for t in tasks)}")


OWN_TASK_COUNT = len(TASKS)  # everything defined above; the private builder appends after this

if __name__ == "__main__":
    write_tasks(OUT, OWN_BLOCKS, TASKS)
