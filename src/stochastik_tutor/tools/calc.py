"""Paket C: exact calculations with SymPy and SciPy instead of LLM arithmetic.

These functions are the ground truth for numbers. They are used
- by the guardrail tests and the evaluation, to know the correct result, and
- later as tools the LLM can call (tool calling), so it never computes by itself.

The tool descriptions for the LLM are in tools/registry.py.
TODO Paket C: pass registry.ollama_tool_specs() to the tutor model and run the tool calls
(needs a model that supports tools, e.g. qwen2.5 or qwen3 in Ollama).
"""

from __future__ import annotations

import ast
import math
import re

import sympy
from scipy import stats


def bayes_posterior(prior: float, sensitivity: float, false_positive_rate: float) -> float:
    """P(K | +) from prevalence P(K), sensitivity P(+ | K) and false-positive rate P(+ | not K)."""
    for name, value in [("prior", prior), ("sensitivity", sensitivity), ("false_positive_rate", false_positive_rate)]:
        if not 0 <= value <= 1:
            raise ValueError(f"{name} muss zwischen 0 und 1 liegen, ist aber {value}.")
    p_positive = sensitivity * prior + false_positive_rate * (1 - prior)
    if p_positive == 0:
        raise ValueError("P(+) ist 0, die bedingte Wahrscheinlichkeit ist nicht definiert.")
    return sensitivity * prior / p_positive


def binomial_pmf(n: int, k: int, p: float) -> float:
    return float(stats.binom.pmf(k, n, p))


def binomial_cdf(n: int, k: int, p: float) -> float:
    """P(X <= k) for X ~ Bin(n, p)."""
    return float(stats.binom.cdf(k, n, p))


def normal_cdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """P(X <= x) for X ~ N(mu, sigma^2)."""
    return float(stats.norm.cdf(x, loc=mu, scale=sigma))


def poisson_pmf(lam: float, k: int) -> float:
    return float(stats.poisson.pmf(k, lam))


def poisson_cdf(lam: float, k: int) -> float:
    """P(X <= k) for X ~ Poi(lam)."""
    return float(stats.poisson.cdf(k, lam))


def geometric_pmf(p: float, k: int) -> float:
    """P(X = k) for X ~ Geom(p) on {1, 2, ...} (number of trials up to the first success)."""
    return float(stats.geom.pmf(k, p))


def exponential_cdf(lam: float, x: float) -> float:
    """P(X <= x) for X ~ Exp(lam)."""
    return float(stats.expon.cdf(x, scale=1 / lam))


def total_probability(priors: list[float], likelihoods: list[float]) -> float:
    """P(B) = sum P(A_i) P(B | A_i) over a partition A_1, ..., A_n."""
    if len(priors) != len(likelihoods):
        raise ValueError("priors und likelihoods müssen gleich lang sein.")
    if abs(sum(priors) - 1) > 1e-9:
        raise ValueError(f"Die A-priori-Wahrscheinlichkeiten summieren sich zu {sum(priors)}, nicht zu 1.")
    return sum(a * b for a, b in zip(priors, likelihoods))


def bayes_general(priors: list[float], likelihoods: list[float], index: int) -> float:
    """P(A_index | B) for a partition A_1, ..., A_n (index counts from 0)."""
    return priors[index] * likelihoods[index] / total_probability(priors, likelihoods)


def expectation(values: list[float], probabilities: list[float]) -> float:
    if abs(sum(probabilities) - 1) > 1e-9:
        raise ValueError(f"Die Wahrscheinlichkeiten summieren sich zu {sum(probabilities)}, nicht zu 1.")
    return sum(v * q for v, q in zip(values, probabilities))


def variance(values: list[float], probabilities: list[float]) -> float:
    mean = expectation(values, probabilities)
    return sum((v - mean) ** 2 * q for v, q in zip(values, probabilities))


def normal_approx_binomial(n: int, p: float, k: float, continuity: bool = False) -> float:
    """P(X <= k) for X ~ Bin(n, p) via the normal approximation, optionally with the 1/2 correction."""
    mu, sigma = n * p, math.sqrt(n * p * (1 - p))
    return normal_cdf(k + 0.5 if continuity else k, mu, sigma)


def regression_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least-squares line y = a*x + b, returns (a, b)."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Es braucht mindestens zwei Wertepaare gleicher Länge.")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("Alle x-Werte sind gleich, die Steigung ist nicht definiert.")
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return a, my - a * mx


def t_statistic(data: list[float], mu0: float) -> float:
    """t = (mean - mu0) / (s / sqrt(n)) with the sample standard deviation s."""
    return float(stats.ttest_1samp(data, mu0).statistic)


# ---------- arithmetic from text, without running arbitrary code ----------
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Call, ast.Name, ast.Load,
                  ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)
_FUNCTIONS = {"exp": math.exp, "sqrt": math.sqrt, "log": math.log, "ln": math.log}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float | None:
    """Evaluate + - * / ** and exp/sqrt/log on numbers. Anything else returns None.

    German input is accepted: '0,5 · 3', '2^3', '1 − e^(−0,75)'.
    """
    text = (expression.replace("−", "-").replace("·", "*").replace("×", "*").replace(":", "/")
            .replace("^", "**").replace(",", "."))
    text = re.sub(r"\be\*\*", "exp", text)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return None
        if isinstance(node, ast.Name) and node.id not in _FUNCTIONS and node.id not in _CONSTANTS:
            return None
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS):
            return None
    try:
        value = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, {**_FUNCTIONS, **_CONSTANTS})
    except (ArithmeticError, TypeError, ValueError, OverflowError):
        return None
    return float(value) if isinstance(value, (int, float)) else None


def check_result(student_result: str, solution: float, rel_tol: float = 0.005) -> bool:
    """Is the student's result right? Accepts '15,4 %', '18/117', '0.1538'. Never returns the solution."""
    text = student_result.strip()
    percent = text.endswith("%")
    value = safe_eval(text.rstrip("%").strip())
    if value is None:
        raise ValueError(f"'{student_result}' ist keine Zahl oder kein Rechenausdruck.")
    if percent:
        value /= 100
    return abs(value - solution) <= max(abs(solution) * rel_tol, 1e-9)


_FORMULA = re.compile(r"^[A-Za-z0-9_+\-*/^().,\s]*$")


def simplify(expression: str) -> str:
    """Simplify a formula given as text, e.g. 'n*p*(1-p) + n*p**2' -> 'n*p*(n*p - p + 1)'.

    SymPy's parser runs Python eval, so only plain formula characters are accepted.
    """
    if not _FORMULA.match(expression) or "__" in expression:
        raise ValueError("Nur Buchstaben, Zahlen und + - * / ^ ( ) sind erlaubt.")
    return str(sympy.simplify(sympy.sympify(expression.replace("^", "**"))))
