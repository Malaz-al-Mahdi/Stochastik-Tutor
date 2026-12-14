from stochastik_tutor.llm import OfflineLLM, OllamaClient
from stochastik_tutor.pipeline import build_tutor
from stochastik_tutor.schemas import Message, TutorRequest
from stochastik_tutor.tools.registry import call_tool, ollama_tool_specs


class FakeOllama(OllamaClient):
    """Replays prepared /api/chat answers and remembers every request."""

    def __init__(self, replies):
        super().__init__("fake")
        self.replies = list(replies)
        self.requests = []

    def _post(self, payload):
        self.requests.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"message": reply}


def tool_call(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def test_client_runs_tool_and_sends_result_back():
    client = FakeOllama([
        tool_call("rechne", {"ausdruck": "0,9 * 0,01 + 0,05 * 0,99"}),
        {"role": "assistant", "content": "P(positiv) ist dein Nenner. Was steht im Zähler?"},
    ])
    trace = []
    text = client.complete("system", [Message("user", "Frage")], tools=ollama_tool_specs(),
                           run_tool=call_tool, trace=trace)
    assert text.startswith("P(positiv)")
    assert trace == [{"tool": "rechne", "arguments": {"ausdruck": "0,9 * 0,01 + 0,05 * 0,99"}, "result": "0.0585"}]
    second = client.requests[1]["messages"]
    assert second[-1] == {"role": "tool", "tool_name": "rechne", "content": "0.0585"}
    assert second[-2]["tool_calls"]  # the model's own call is sent back too


def test_client_without_tools_sends_no_tools_field():
    client = FakeOllama([{"role": "assistant", "content": "Hinweis"}])
    assert client.complete("system", [Message("user", "Frage")]) == "Hinweis"
    assert "tools" not in client.requests[0]


def test_model_without_tool_support_falls_back_to_plain_answer():
    client = FakeOllama([RuntimeError('Ollama-Fehler 400: {"error":"phi does not support tools"}'),
                         {"role": "assistant", "content": "Hinweis"}])
    assert client.complete("s", [Message("user", "F")], tools=ollama_tool_specs(), run_tool=call_tool) == "Hinweis"
    assert "tools" not in client.requests[1]


def test_endless_tool_calls_stop_with_an_error():
    import pytest

    client = FakeOllama([tool_call("rechne", {"ausdruck": "1+1"})] * 10)
    with pytest.raises(RuntimeError, match="Werkzeugrunden"):
        client.complete("s", [Message("user", "F")], tools=ollama_tool_specs(), run_tool=call_tool)


def test_tutor_logs_tool_calls_and_guardrail_still_checks_answer():
    llm = OfflineLLM(reply="Das Ergebnis ist 0,1538.",
                     tool_calls=[("bayes", {"priors": [0.01, 0.99], "likelihoods": [0.9, 0.05], "index": 0})])
    tutor = build_tutor(tutor_llm=llm, judge_llm=OfflineLLM(leak_verdict="JA"))
    tutor.use_tools = True
    response = tutor.respond(TutorRequest("Bayes-Aufgabe", known_solution="0.1538"))
    assert response.tool_calls[0]["result"] == "0.153846"
    assert "0,1538" not in response.text  # the tool result leaked into the draft, the guardrail caught it
    assert "Rechenwerkzeuge" in llm.calls[0][0]


def test_thinking_without_answer_is_retried_with_thinking_off():
    import copy

    llm = FakeOllama([{"role": "assistant", "content": "", "thinking": "lange Überlegung ..."},
                      {"role": "assistant", "content": "Schau auf Folie 8."}])
    llm.think = "1"
    llm._post_orig = llm._post
    llm._post = lambda payload: llm._post_orig(copy.deepcopy(payload))  # keep each request as it was sent
    assert llm.complete("system", [Message("user", "Frage")]) == "Schau auf Folie 8."
    first, second = llm.requests
    assert first["think"] is True and first["options"]["num_predict"] > 2000  # room for thinking
    assert second["think"] is False and second["options"]["num_predict"] == 2000
    assert llm.think == "1"  # setting restored


def test_tool_with_nonsense_parameters_reports_an_error():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy warns about the division by zero
        result = call_tool("normalapprox_binomial", {"k": 0, "n": 0, "p": 0, "continuity": False})
    assert result.startswith("Fehler") and "nan" not in result
