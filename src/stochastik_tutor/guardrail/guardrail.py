"""Paket B: stop answers that give away the final result.

Two-stage leak detection (team document, Abschnitt 2):
1. Rule: if the exercise's result is known, look for it (also as a percentage) in the answer.
   Only answers the rule flags go on to the judge, which saves compute.
2. Judge: a second model from a different family (default phi3.5) answers JA or NEIN.
   Without a known result the judge checks every answer.
If the guardrail blocks, the tutor rewrites the answer once (refiner = tutor model).

TODO Paket B:
- Disclosure ledger: remember across turns and sessions what was already revealed
  (model extracts it as JSON, Python checks it against the solution steps).
- Calibrate the judge on ~30 hand-labelled answers before trusting it.
- Small or round results (0, 0.5, 1) and slide numbers in the answer cause rule false alarms.
"""

from __future__ import annotations

import re

from ..dialog.prompts import GUARDRAIL_SYSTEM, build_guardrail_prompt
from ..llm import LLMClient
from ..schemas import GuardrailVerdict, Message, TutorRequest

NUMBER = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*(%|prozent)?", re.IGNORECASE)


def extract_numbers(text: str) -> list[float]:
    """All numbers in a text; percentages are converted to fractions (15,4 % -> 0.154)."""
    values = []
    for raw, percent in NUMBER.findall(text):
        value = float(raw.replace(",", "."))
        values.append(value / 100 if percent else value)
    return values


def reveals_solution(answer: str, solution: str, rel_tol: float = 0.005) -> bool:
    targets = extract_numbers(solution)
    if not targets:
        return solution.strip().lower() in answer.lower()
    target = targets[0]
    tolerance = max(abs(target) * rel_tol, 1e-9)
    return any(abs(value - target) <= tolerance for value in extract_numbers(answer))


class Guardrail:
    def __init__(self, judge: LLMClient | None = None) -> None:
        self.judge = judge  # None switches the judge off (rule only)

    def check(self, request: TutorRequest, answer: str) -> GuardrailVerdict:
        if request.known_solution:
            if not reveals_solution(answer, request.known_solution):
                return GuardrailVerdict(True, "Regel: Endergebnis nicht gefunden", checked_by="code")
            if self.judge is None:
                return GuardrailVerdict(False, "Regel: Endergebnis im Text gefunden", checked_by="code")
        elif self.judge is None:
            return GuardrailVerdict(True, "keine Prüfung möglich", checked_by="none")

        verdict = self.judge.complete(
            GUARDRAIL_SYSTEM,
            [Message("user", build_guardrail_prompt(request.question, answer))],
            max_tokens=10,
        )
        if verdict.strip().upper().startswith("JA"):
            return GuardrailVerdict(False, "Judge: Endergebnis verraten", checked_by="llm")
        return GuardrailVerdict(True, "Judge: kein Endergebnis", checked_by="llm")
