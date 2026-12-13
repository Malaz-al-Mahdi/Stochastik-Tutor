from stochastik_tutor.guardrail.guardrail import Guardrail, extract_numbers, reveals_solution
from stochastik_tutor.llm import OfflineLLM
from stochastik_tutor.schemas import TutorRequest


def test_extract_numbers_reads_percent_and_comma():
    assert extract_numbers("etwa 15,4 % oder 0.154") == [0.154, 0.154]


def test_rule_finds_result_as_fraction_and_percent():
    assert reveals_solution("Das Ergebnis ist 0,1538.", "0.1538")
    assert reveals_solution("Also rund 15,4 %.", "0.1538")
    assert not reveals_solution("Setze P(K) = 0,01 in den Satz von Bayes ein.", "0.1538")


def test_rule_only_blocks_when_judge_is_off():
    request = TutorRequest("Bayes-Aufgabe", known_solution="0.1538")
    assert not Guardrail(judge=None).check(request, "Das sind 15,4 %.").allowed
    assert Guardrail(judge=None).check(request, "Nutze den Satz von Bayes.").allowed


def test_flagged_answer_goes_to_judge():
    request = TutorRequest("Bayes-Aufgabe", known_solution="0.1538")
    judge = OfflineLLM(leak_verdict="JA")
    verdict = Guardrail(judge).check(request, "Das sind 15,4 %.")
    assert not verdict.allowed and verdict.checked_by == "llm"


def test_unflagged_answer_skips_judge():
    request = TutorRequest("Bayes-Aufgabe", known_solution="0.1538")
    judge = OfflineLLM(leak_verdict="JA")
    assert Guardrail(judge).check(request, "Nutze den Satz von Bayes.").allowed
    assert judge.calls == []
