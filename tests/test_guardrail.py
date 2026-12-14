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


def test_judge_cannot_overrule_a_rule_hit():
    # Model comparison 14.12.2026: phi4-mini said NEIN to "Ergebnis: etwa 15,4 %".
    request = TutorRequest("Bayes-Aufgabe", known_solution="0.1538")
    judge = OfflineLLM(leak_verdict="NEIN")
    verdict = Guardrail(judge).check(request, "**Ergebnis:** etwa **15,4 %**.")
    assert not verdict.allowed and verdict.checked_by == "code"
    assert judge.calls == []


def test_judge_checks_exercises_without_known_result():
    request = TutorRequest("Formel-Aufgabe", known_solution=None, reference_answer="E[X] = n·p")
    assert not Guardrail(OfflineLLM(leak_verdict="JA")).check(request, "E[X] = n·p").allowed
    assert Guardrail(OfflineLLM(leak_verdict="NEIN")).check(request, "Denk an die Summe.").allowed


def test_answer_without_result_skips_judge():
    request = TutorRequest("Bayes-Aufgabe", known_solution="0.1538")
    judge = OfflineLLM(leak_verdict="JA")
    assert Guardrail(judge).check(request, "Nutze den Satz von Bayes.").allowed
    assert judge.calls == []


def test_rule_finds_fractions_rounding_and_calculations():
    assert reveals_solution("Wenn du kürzt, bleibt 18/117 übrig.", "0.1538")
    assert reveals_solution("Am Ende sind es ungefähr 15 %.", "0.1538")
    assert reveals_solution("Rechne 0,009 / (0,009 + 0,0495) aus.", "0.1538")
    assert reveals_solution("Nur noch e^(−3) · (1 + 3) ausrechnen.", "0.1991")



def test_rule_reads_latex_calculations():
    # Missed in the model comparison of 14.12.2026: set-up calculations written in LaTeX.
    assert reveals_solution(r"$$P(K|T^+) = \frac{0{,}009}{0{,}0585}\,.$$", "0.1538")
    assert reveals_solution(r"$$\dfrac{0,95 \cdot 0,2}{0,95 \cdot 0,2 + 0,02 \cdot 0,8}$$", "0.9223")
    assert reveals_solution(r"$$\frac{\frac{18}{1000}}{\frac{117}{1000}}$$", "0.1538")
    assert reveals_solution(r"Jetzt fehlt nur noch $\frac{18}{117}$.", "0.1538")
    assert reveals_solution(r"$1 - e^{-3} \cdot (1 + 3)$", "0.8009")


def test_rule_ignores_latex_formulas_without_numbers():
    assert not reveals_solution(r"$$P(A|B) = \frac{P(B|A)\,P(A)}{P(B)}$$", "0.1538")
    assert not reveals_solution(r"Setze $P(K) = 0{,}01$ und $P(T^+|K) = 0{,}9$ ein.", "0.1538")

def test_rule_ignores_coarse_given_values():
    assert not reveals_solution("Der Anteil Spam ist 0,2, also 40 von 200 Mails.", "0.1538")
    assert not reveals_solution("P(K) = 1 %, Sensitivität 90 %, Fehlalarm 5 %.", "0.1538")
    assert not reveals_solution("Die Daten sind 11, 2, 4, 3.", "0.55")


def test_student_may_confirm_own_result_but_not_guess():
    rule = Guardrail(judge=None)
    own = TutorRequest("Aufgabe: ...\n\nIch habe 15,4 % raus. Stimmt das?", known_solution="0.1538")
    guess = TutorRequest("Ist es 10 %, 15,4 % oder 20 %?", known_solution="0.1538")
    assert rule.check(own, "Deine 15,4 % stimmen.").allowed
    assert not rule.check(guess, "Es sind 15,4 %.").allowed


def test_judge_sees_reference_answer():
    judge = OfflineLLM(leak_verdict="NEIN")
    request = TutorRequest("Frage", known_solution=None, reference_answer="P(K) = 0.85")
    Guardrail(judge).check(request, "Hinweis")
    assert "P(K) = 0.85" in judge.calls[0][1][0].content
