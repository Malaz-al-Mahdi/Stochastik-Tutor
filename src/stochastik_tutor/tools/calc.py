"""Paket C: exact calculations with SymPy and SciPy instead of LLM arithmetic.

These functions are the ground truth for numbers. They are used
- by the guardrail tests and the evaluation, to know the correct result, and
- later as tools the LLM can call (tool calling), so it never computes by itself.

TODO Paket C:
- Expose the functions as Claude tools (tool calling) in the tutor pipeline.
- Add the distributions you need for the exercise sheets (Poisson, geometric, ...).
"""

from __future__ import annotations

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


def simplify(expression: str) -> str:
    """Simplify a formula given as text, e.g. 'n*p*(1-p) + n*p**2' -> 'n*p*(n*p - p + 1)'."""
    return str(sympy.simplify(sympy.sympify(expression)))
