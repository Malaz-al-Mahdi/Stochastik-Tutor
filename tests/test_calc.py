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


def test_more_distributions_against_known_values():
    from stochastik_tutor.tools import calc

    assert calc.poisson_cdf(2.25, 2) == pytest.approx(0.6093, abs=1e-4)
    assert calc.geometric_pmf(0.5, 2) == pytest.approx(0.25)
    assert calc.total_probability([0.5, 0.3, 0.2], [0.9, 0.8, 0.8]) == pytest.approx(0.85)
    assert calc.bayes_general([0.5, 0.3, 0.2], [0.9, 0.8, 0.8], 0) == pytest.approx(9 / 17)
    assert calc.regression_line([3, 5, 4], [17, 32, 23]) == pytest.approx((7.5, -6))
    assert calc.variance([1, 2, 3, 4, 5, 6], [1 / 6] * 6) == pytest.approx(35 / 12)


def test_safe_eval_reads_german_notation_and_refuses_code():
    from stochastik_tutor.tools.calc import safe_eval

    assert safe_eval("0,009 / (0,009 + 0,0495)") == pytest.approx(0.153846, abs=1e-6)
    assert safe_eval("e^(−3) · (1 + 3)") == pytest.approx(0.1991, abs=1e-4)
    assert safe_eval("__import__('os').getcwd()") is None
    assert safe_eval("(1).__class__") is None


def test_check_result_says_right_or_wrong_only():
    from stochastik_tutor.tools.calc import check_result

    assert check_result("15,4 %", 0.1538)
    assert check_result("18/117", 0.1538)
    assert not check_result("0,9", 0.1538)


def test_simplify_refuses_code():
    with pytest.raises(ValueError):
        simplify("__import__('os')")


def test_tool_registry_specs_and_calls():
    from stochastik_tutor.tools.registry import TOOLS, call_tool, ollama_tool_specs

    specs = ollama_tool_specs()
    assert len(specs) == len(TOOLS) and all(s["function"]["parameters"]["type"] == "object" for s in specs)
    assert call_tool("bayes", {"priors": [0.01, 0.99], "likelihoods": [0.9, 0.05], "index": 0}) == "0.153846"
    assert call_tool("rechne", '{"ausdruck": "2^3"}') == "8"
    assert call_tool("regressionsgerade", {"xs": [3, 5, 4], "ys": [17, 32, 23]}) == "7.5, -6"
    assert call_tool("gibtsnicht", {}).startswith("Fehler")
    assert call_tool("binomial_pmf", {"n": 3}).startswith("Fehler")
