import pytest

from stochastik_tutor.tools.calc import bayes_posterior, binomial_pmf, normal_cdf, simplify


def test_bayes_example_from_the_slides():
    assert bayes_posterior(0.01, 0.9, 0.05) == pytest.approx(0.009 / 0.0585)


def test_bayes_rejects_invalid_probability():
    with pytest.raises(ValueError):
        bayes_posterior(1.5, 0.9, 0.05)


def test_binomial_and_normal():
    assert binomial_pmf(n=3, k=1, p=0.5) == pytest.approx(0.375)
    assert normal_cdf(0) == pytest.approx(0.5)


def test_simplify_binomial_variance():
    assert simplify("n*p - n*p**2") in {"n*p*(1 - p)", "-n*p*(p - 1)"}
