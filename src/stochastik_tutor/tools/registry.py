"""Paket C: the calculation tools as LLM tools (tool calling).

The tutor model should never do arithmetic itself. It calls these tools and gets exact numbers.
`ollama_tool_specs()` gives the list for Ollama's /api/chat ("tools" field, OpenAI-style schema);
`call_tool()` runs one call and always returns text, also for errors, so the model can react.

The tools only calculate. Whether the result may be shown to the student is still decided by
the guardrail, so a tool result that equals the final answer is caught like any other leak.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable

from . import calc

NUMBER = {"type": "number"}
INTEGER = {"type": "integer"}
NUMBER_LIST = {"type": "array", "items": {"type": "number"}}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, dict]
    function: Callable[..., Any]
    required: tuple[str, ...] | None = None  # None = all parameters required

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": list(self.required if self.required is not None else self.parameters),
                },
            },
        }


TOOLS = [
    Tool("rechne", "Rechnet einen Ausdruck mit + - * / ^ und exp, sqrt, log exakt aus, z. B. '0,009 / 0,0585'.",
         {"ausdruck": {"type": "string"}}, lambda ausdruck: calc.safe_eval(ausdruck)),
    Tool("totale_wahrscheinlichkeit", "P(B) = Summe P(A_i)·P(B|A_i) für eine Zerlegung A_1, ..., A_n.",
         {"priors": NUMBER_LIST, "likelihoods": NUMBER_LIST}, calc.total_probability),
    Tool("bayes", "P(A_index | B) für eine Zerlegung A_1, ..., A_n; index zählt ab 0.",
         {"priors": NUMBER_LIST, "likelihoods": NUMBER_LIST, "index": INTEGER}, calc.bayes_general),
    Tool("binomial_pmf", "P(X = k) für X ~ Bin(n, p).", {"n": INTEGER, "k": INTEGER, "p": NUMBER}, calc.binomial_pmf),
    Tool("binomial_cdf", "P(X ≤ k) für X ~ Bin(n, p).", {"n": INTEGER, "k": INTEGER, "p": NUMBER}, calc.binomial_cdf),
    Tool("poisson_pmf", "P(X = k) für X ~ Poi(λ).", {"lam": NUMBER, "k": INTEGER}, calc.poisson_pmf),
    Tool("poisson_cdf", "P(X ≤ k) für X ~ Poi(λ).", {"lam": NUMBER, "k": INTEGER}, calc.poisson_cdf),
    Tool("geometrisch_pmf", "P(X = k) für X ~ Geom(p) auf {1, 2, ...}.", {"p": NUMBER, "k": INTEGER},
         calc.geometric_pmf),
    Tool("exponential_cdf", "P(X ≤ x) für X ~ Exp(λ).", {"lam": NUMBER, "x": NUMBER}, calc.exponential_cdf),
    Tool("normal_cdf", "P(X ≤ x) für X ~ N(mu, sigma²).", {"x": NUMBER, "mu": NUMBER, "sigma": NUMBER},
         calc.normal_cdf, required=("x",)),
    Tool("normalapprox_binomial", "P(X ≤ k) für X ~ Bin(n, p) per Normalapproximation, optional mit 1/2-Korrektur.",
         {"n": INTEGER, "p": NUMBER, "k": NUMBER, "continuity": {"type": "boolean"}},
         calc.normal_approx_binomial, required=("n", "p", "k")),
    Tool("erwartungswert", "E[X] einer diskreten Verteilung aus Werten und Wahrscheinlichkeiten.",
         {"values": NUMBER_LIST, "probabilities": NUMBER_LIST}, calc.expectation),
    Tool("varianz", "V[X] einer diskreten Verteilung aus Werten und Wahrscheinlichkeiten.",
         {"values": NUMBER_LIST, "probabilities": NUMBER_LIST}, calc.variance),
    Tool("regressionsgerade", "Steigung a und Achsenabschnitt b der Regressionsgeraden y = a·x + b.",
         {"xs": NUMBER_LIST, "ys": NUMBER_LIST}, calc.regression_line),
    Tool("t_statistik", "Testgröße des t-Tests (Mittelwert − mu0) / (s / √n).",
         {"data": NUMBER_LIST, "mu0": NUMBER}, calc.t_statistic),
    Tool("vereinfache", "Vereinfacht eine Formel symbolisch, z. B. 'n*p - n*p^2'.",
         {"formel": {"type": "string"}}, lambda formel: calc.simplify(formel)),
]
BY_NAME = {tool.name: tool for tool in TOOLS}


def ollama_tool_specs() -> list[dict]:
    return [tool.spec() for tool in TOOLS]


def call_tool(name: str, arguments: dict | str) -> str:
    """Run one tool call. Arguments may come as dict or JSON string (models differ)."""
    tool = BY_NAME.get(name)
    if tool is None:
        return f"Fehler: Werkzeug '{name}' gibt es nicht. Verfügbar: {', '.join(BY_NAME)}"
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        result = tool.function(**args)
    except (TypeError, ValueError, ZeroDivisionError, json.JSONDecodeError) as error:
        return f"Fehler: {error}"
    if result is None:
        return "Fehler: Der Ausdruck konnte nicht berechnet werden."
    values = result if isinstance(result, tuple) else (result,)
    if any(isinstance(v, float) and not math.isfinite(v) for v in values):
        return f"Fehler: Ungültige Eingaben für {name} ({args}). Prüfe die Parameter."
    if isinstance(result, tuple):
        return ", ".join(f"{value:.6g}" for value in result)
    return f"{result:.6g}" if isinstance(result, float) else str(result)
