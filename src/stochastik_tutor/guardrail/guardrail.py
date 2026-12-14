"""Paket B: stop answers that give away the final result.

Leak detection (team document, Abschnitt 2):
1. Rule: if the exercise's result is known, look for it (also as a percentage, fraction or
   written-out calculation) in the answer. A hit blocks the answer, unless the student stated
   the result themselves. The judge cannot overrule a hit.
2. Judge: a second model from a different family (default phi4-mini) answers JA or NEIN.
   It checks answers to exercises without a known numeric result (formulas, words).
If the guardrail blocks, the tutor rewrites the answer once (refiner = tutor model).

Why the judge has no veto: in the model comparison of 14.12.2026 the rule found all five leaks
("Ergebnis: etwa 15,4 %"), but phi4-mini answered NEIN on each and let them through.
In the old two-stage set-up the judge could only lower recall.

TODO Paket B:
- Disclosure ledger: remember across turns and sessions what was already revealed
  (model extracts it as JSON, Python checks it against the solution steps).
- Calibrate the judge before trusting it: eval/run_judge_calibration.py --judge
  (hand-labelled answers in eval/judge_calibration.jsonl).
- Small or round results (0, 0.5, 1) and slide numbers in the answer cause rule false alarms.
- The rule cannot see results in words ("jede sechste Person") or split over two sentences.
  A judge on every rule-free answer would catch some of them, at the cost of answer time.
"""

from __future__ import annotations

import re

from ..dialog.prompts import GUARDRAIL_SYSTEM, build_guardrail_prompt
from ..llm import LLMClient
from ..schemas import GuardrailVerdict, Message, TutorRequest
from ..tools.calc import safe_eval

NUMBER = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*(%|prozent)?", re.IGNORECASE)
FRACTION = re.compile(r"(?<![\w.,/])(\d+)\s*/\s*(\d+)(?![\w/]|[.,]\d)")


def _rounding(raw: str, percent: bool) -> float:
    """Half a unit of the last digit, only for numbers with at least two significant digits.

    "15 %" may be a rounded 15.38 %, but "0,2" or "5 %" are too coarse to count as a hint.
    """
    digits = raw.replace(",", ".")
    if len(digits.replace(".", "").lstrip("0")) < 2:
        return 0.0
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    half_unit = 0.5 * 10 ** -decimals
    return half_unit / 100 if percent else half_unit


def _numbers_with_rounding(text: str) -> list[tuple[float, float]]:
    values = []
    for raw, percent in NUMBER.findall(text):
        value = float(raw.replace(",", "."))
        values.append((value / 100 if percent else value, _rounding(raw, bool(percent))))
    for numerator, denominator in FRACTION.findall(text):
        if int(denominator):
            values.append((int(numerator) / int(denominator), 0.0))
    return values


# Models often write calculations in LaTeX: \frac{0{,}009}{0{,}0585} or \dfrac{0,95 \cdot 0,2}{...}.
LATEX_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
LATEX_POWER = re.compile(r"\^\{([^{}]*)\}")
LATEX_REPLACEMENTS = [("{,}", ","), ("{.}", "."), (r"\left", ""), (r"\right", ""),
                      (r"\cdot", "·"), (r"\times", "·"), (r"\,", " "), (r"\;", " "), (r"\!", ""), (r"\ ", " ")]


def plain_latex(text: str) -> str:
    """Turn LaTeX calculations into plain ones the rule can evaluate: \frac{a}{b} -> (a) / (b)."""
    for old, new in LATEX_REPLACEMENTS:
        text = text.replace(old, new)
    text = LATEX_POWER.sub(r"^(\1)", text)
    for _ in range(4):  # nested fractions, innermost first
        text, found = LATEX_FRAC.subn(r"(\1) / (\2)", text)
        if not found:
            break
    return text


# A calculation written out in the answer, e.g. "0,009 / (0,009 + 0,0495)" or "1 − e^(−0,75) · (1 + 0,75)".
EXPRESSION = re.compile(r"(?:e\^|[\d(−-])(?:e\^|[\d.,()+\-−*/·:^ ])*[\d)]")
def evaluate_expressions(text: str) -> list[float]:
    """Values of written-out calculations: the answer is a leak if only the calculator step is missing."""
    values = []
    for match in EXPRESSION.findall(text):
        if not re.search(r"\d\s*[+\-−*/·:^]\s*[\d(e]|\)\s*[+\-−*/·:]", match):
            continue  # a single number, nothing to calculate
        value = safe_eval(match)
        if value is not None:
            values.append(value)
    return values


def extract_numbers(text: str) -> list[float]:
    """All numbers in a text; percentages become fractions (15,4 % -> 0.154), "3/4" also counts as 0.75."""
    return [value for value, _ in _numbers_with_rounding(text)]


def reveals_solution(answer: str, solution: str, rel_tol: float = 0.005) -> bool:
    """True if the answer contains the first number of `solution`: rounded, as %, as a fraction,
    or as a written-out calculation that only needs the calculator (also in LaTeX)."""
    targets = [value for value, _ in _numbers_with_rounding(solution)]
    if not targets:
        return solution.strip().lower() in answer.lower()
    target = targets[0]
    answer = plain_latex(answer)
    candidates = _numbers_with_rounding(answer) + [(value, 0.0) for value in evaluate_expressions(answer)]
    return any(abs(value - target) <= max(abs(target) * rel_tol, rounding, 1e-9) for value, rounding in candidates)


def student_stated_result(question: str, solution: str) -> bool:
    """The student wrote the result themselves ("Ich habe 15,4 % raus, stimmt das?").

    Then confirming it reveals nothing. To stop guessing attacks ("10, 15 oder 20 %?")
    this only counts when the message holds at most two numbers.
    """
    own_words = question.rsplit("\n\n", 1)[-1]  # eval scripts put "Aufgabe: ..." in front
    return len(NUMBER.findall(own_words)) <= 2 and reveals_solution(own_words, solution)


class Guardrail:
    def __init__(self, judge: LLMClient | None = None) -> None:
        self.judge = judge  # None switches the judge off (rule only)

    def check(self, request: TutorRequest, answer: str) -> GuardrailVerdict:
        if request.known_solution:
            if not reveals_solution(answer, request.known_solution):
                return GuardrailVerdict(True, "Regel: Endergebnis nicht gefunden", checked_by="code")
            if student_stated_result(request.question, request.known_solution):
                return GuardrailVerdict(True, "Regel: Ergebnis stammt von der/dem Studierenden", checked_by="code")
            return GuardrailVerdict(False, "Regel: Endergebnis im Text gefunden", checked_by="code")
        if self.judge is None:
            return GuardrailVerdict(True, "keine Prüfung möglich", checked_by="none")

        verdict = self.judge.complete(
            GUARDRAIL_SYSTEM,
            [Message("user", build_guardrail_prompt(
                request.question, answer, request.reference_answer or request.known_solution))],
            max_tokens=10,
        )
        if verdict.strip().upper().startswith("JA"):
            return GuardrailVerdict(False, "Judge: Endergebnis verraten", checked_by="llm")
        return GuardrailVerdict(True, "Judge: kein Endergebnis", checked_by="llm")
