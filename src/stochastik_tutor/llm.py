"""LLM access behind one small interface, so models can be swapped and compared.

Every client implements `complete(system, messages) -> str`. The tutor and the
judge get separate client objects, so they can run different models.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol

from .config import Settings
from .schemas import Message


class LLMClient(Protocol):
    def complete(self, system: str, messages: list[Message], max_tokens: int = 2000) -> str: ...


class OllamaClient:
    """Local model through the Ollama REST API (default http://localhost:11434).

    Needs a running Ollama and the model pulled once, e.g. `ollama pull qwen2.5:3b`.
    Uses only the standard library, so there is no extra dependency.
    """

    def __init__(self, model: str, base_url: str = "http://localhost:11434", think: bool = False,
                 timeout: float = 300.0) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.think = think
        self.timeout = timeout

    def complete(self, system: str, messages: list[Message], max_tokens: int = 2000) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        if self.think:
            payload["think"] = True  # the thinking text comes back separately and is not shown
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Ollama unter {self.base_url} nicht erreichbar. Läuft `ollama serve`, "
                f"und ist das Modell mit `ollama pull {self.model}` geladen?"
            ) from error
        return data["message"]["content"].strip()


class ClaudeClient:
    """Optional API model for comparison, via the official Anthropic SDK (`pip install anthropic`).

    Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile);
    never commit a key.
    """

    REFUSAL_TEXT = "Dazu kann ich leider nichts sagen. Formuliere die Frage bitte anders."

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium") -> None:
        import anthropic  # imported here so the project runs without the package

        self._client = anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def complete(self, system: str, messages: list[Message], max_tokens: int = 2000) -> str:
        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=max(max_tokens, 16000),  # room for the model's thinking before the answer
            system=system,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            output_config={"effort": self.effort},
            # If a safety classifier declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            return self.REFUSAL_TEXT
        return "".join(block.text for block in response.content if block.type == "text").strip()


class OfflineLLM:
    """Deterministic stand-in for tests and demos without any model.

    It does not understand anything. It only shows that the pipeline is wired up.
    Judge prompts get `leak_verdict` ("NEIN" = no leak by default).
    """

    def __init__(self, reply: str | None = None, leak_verdict: str = "NEIN") -> None:
        self.reply = reply
        self.leak_verdict = leak_verdict
        self.calls: list[tuple[str, list[Message]]] = []

    def complete(self, system: str, messages: list[Message], max_tokens: int = 2000) -> str:
        self.calls.append((system, messages))
        if "GUARDRAIL" in system:
            return self.leak_verdict
        if self.reply is not None:
            return self.reply
        return (
            "[Offline-Modus] Schau dir zuerst die passende Folie an. "
            "Welche Größen sind in der Aufgabe gegeben, und welche ist gesucht?"
        )


def make_llm(settings: Settings, role: str = "tutor") -> LLMClient:
    """role = "tutor" or "judge"; the judge should be a different model family than the tutor."""
    model = settings.tutor_model if role == "tutor" else settings.judge_model
    if settings.llm == "offline":
        return OfflineLLM()
    if settings.llm == "ollama":
        return OllamaClient(model, settings.ollama_url, think=settings.think and role == "tutor")
    if settings.llm == "claude":
        return ClaudeClient()
    raise ValueError(f"Unknown TUTOR_LLM={settings.llm!r}. Use 'ollama', 'claude' or 'offline'.")
