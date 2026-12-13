"""Command line: python -m stochastik_tutor "Wie wende ich den Satz von Bayes an?" --level 2"""

from __future__ import annotations

import argparse
import os
import sys

from .pipeline import build_tutor
from .schemas import HintLevel, TutorRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stochastik-Tutor im Terminal")
    parser.add_argument("question")
    parser.add_argument("--level", type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument("--solution", help="bekanntes Endergebnis, das nicht verraten werden darf")
    parser.add_argument("--offline", action="store_true", help="ohne API, nur zum Testen der Verkabelung")
    args = parser.parse_args()

    if args.offline:
        os.environ["TUTOR_LLM"] = "offline"
    sys.stdout.reconfigure(encoding="utf-8")

    tutor = build_tutor()
    response = tutor.respond(TutorRequest(args.question, HintLevel(args.level), known_solution=args.solution))
    print(response.text)
    print()
    print("Quellen:", ", ".join(s.chunk.citation for s in response.sources) or "keine")
    print(f"Guardrail: {'ok' if response.verdict.allowed else 'blockiert'} ({response.verdict.checked_by})"
          + (", neu erzeugt" if response.regenerated else ""))


if __name__ == "__main__":
    main()
