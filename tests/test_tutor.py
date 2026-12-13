from stochastik_tutor.dialog.prompts import build_system_prompt
from stochastik_tutor.llm import OfflineLLM
from stochastik_tutor.pipeline import build_tutor
from stochastik_tutor.schemas import HintLevel, TutorRequest

BAYES = "Wie berechne ich mit dem Satz von Bayes P(krank | positiv)?"


def test_every_level_forbids_the_final_result():
    for level in HintLevel:
        assert "Endergebnis" in build_system_prompt(level)


def test_pipeline_answers_with_sources():
    response = build_tutor().respond(TutorRequest(BAYES))
    assert response.text
    assert response.sources[0].chunk.citation == "Vorlesung 2, Folie 9"
    assert response.verdict.allowed


def test_leaking_answer_is_rewritten_then_replaced_by_fallback():
    leaky = OfflineLLM(reply="Die Lösung ist 15,4 %.")
    judge = OfflineLLM(leak_verdict="JA")
    tutor = build_tutor(tutor_llm=leaky, judge_llm=judge)
    response = tutor.respond(TutorRequest(BAYES, HintLevel.AUSFUEHRLICH, known_solution="0.1538"))
    assert response.regenerated
    assert "15,4" not in response.text
    assert "Vorlesung 2, Folie 9" in response.text
    assert len(leaky.calls) == 2  # first draft + one rewrite
