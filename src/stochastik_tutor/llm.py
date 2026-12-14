"""LLM access behind one small interface, so models can be swapped and compared.

Every client implements `complete(system, messages) -> str`. The tutor and the
judge get separate client objects, so they can run different models.

Tool calling: pass `tools` (specs from tools/registry.py) and `run_tool`. The client then
lets the model call tools until it writes a normal answer, and records every call in `trace`.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable, Protocol

from .config import Settings
from .schemas import Message

ToolRunner = Callable[[str, dict], str]
MAX_TOOL_ROUNDS = 5
# Extra tokens for thinking on top of the answer's limit (Ollama counts both together).
THINK_TOKENS = int(os.getenv("TUTOR_THINK_TOKENS", "6000"))


class LLMClient(Protocol):
    def complete(self, system: str, messages: list[Message], max_tokens: int = 2000,
                 tools: list[dict] | None = None, run_tool: ToolRunner | None = None,
                 trace: list[dict] | None = None) -> str: ...


class OllamaClient:
    """Local model through the Ollama REST API (default http://localhost:11434).

    Needs a running Ollama and the model pulled once, e.g. `ollama pull gpt-oss:20b`.
    Uses only the standard library, so there is no extra dependency.
    """

    def __init__(self, model: str, base_url: str = "http://localhost:11434", think: str = "",
                 timeout: float = 900.0) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.think = think
        self.timeout = timeout

    def _post(self, payload: dict) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama-Fehler {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Ollama unter {self.base_url} nicht erreichbar. Läuft `ollama serve`, "
                f"und ist das Modell mit `ollama pull {self.model}` geladen?"
            ) from error

    def complete(self, system: str, messages: list[Message], max_tokens: int = 2000,
                 tools: list[dict] | None = None, run_tool: ToolRunner | None = None,
                 trace: list[dict] | None = None) -> str:
        chat: list[dict] = [{"role": "system", "content": system}]
        chat += [{"role": m.role, "content": m.content} for m in messages]
        payload = {"model": self.model, "messages": chat, "stream": False, "options": {"num_predict": max_tokens}}
        if self.think == "0":
            payload["think"] = False  # some models (qwen3.5) think by default
        elif self.think:
            # The thinking text comes back separately and is not shown. gpt-oss wants a level.
            # Ollama counts thinking tokens against num_predict, so the answer gets extra room.
            payload["think"] = True if self.think == "1" else self.think
            payload["options"]["num_predict"] = max_tokens + THINK_TOKENS
        if tools and run_tool:
            payload["tools"] = tools

        for _ in range(MAX_TOOL_ROUNDS + 1):
            try:
                data = self._post(payload)
            except RuntimeError as error:
                if "tools" in payload and "does not support tools" in str(error):
                    del payload["tools"]  # model without tool support: answer without tools
                    continue
                raise
            message = data["message"]
            calls = message.get("tool_calls") or []
            if not calls or "tools" not in payload:
                break
            chat.append(message)  # keep thinking and tool calls, the model needs them in the next round
            for call in calls:
                name = call["function"]["name"]
                arguments = call["function"].get("arguments") or {}
                result = run_tool(name, arguments)
                if trace is not None:
                    trace.append({"tool": name, "arguments": arguments, "result": result})
                chat.append({"role": "tool", "tool_name": name, "content": result})
        else:
            raise RuntimeError(f"{self.model} hat nach {MAX_TOOL_ROUNDS} Werkzeugrunden keine Antwort geschrieben.")

        content = message.get("content", "").strip()
        if not content and message.get("thinking"):
            if payload.get("think") not in (False, "low"):
                # Thought until the limit without answering: ask once more with less thinking.
                original, self.think = self.think, "low" if self.model.startswith("gpt-oss") else "0"
                try:
                    return self.complete(system, messages, max_tokens, tools, run_tool, trace)
                finally:
                    self.think = original
            raise RuntimeError(
                f"{self.model} hat nur nachgedacht und keine Antwort geschrieben "
                f"(Tokenlimit erreicht). TUTOR_THINK_TOKENS erhöhen."
            )
        return content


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

    def complete(self, system: str, messages: list[Message], max_tokens: int = 2000,
                 tools: list[dict] | None = None, run_tool: ToolRunner | None = None,
                 trace: list[dict] | None = None) -> str:
        # TODO Paket C: tool calling for the API comparison model (tools are ignored for now).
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

    def __init__(self, reply: str | None = None, leak_verdict: str = "NEIN",
                 tool_calls: list[tuple[str, dict]] | None = None) -> None:
        self.reply = reply
        self.leak_verdict = leak_verdict
        self.tool_calls = tool_calls or []  # calls it pretends to make when tools are offered
        self.calls: list[tuple[str, list[Message]]] = []

    def complete(self, system: str, messages: list[Message], max_tokens: int = 2000,
                 tools: list[dict] | None = None, run_tool: ToolRunner | None = None,
                 trace: list[dict] | None = None) -> str:
        self.calls.append((system, messages))
        if tools and run_tool:
            for name, arguments in self.tool_calls:
                result = run_tool(name, arguments)
                if trace is not None:
                    trace.append({"tool": name, "arguments": arguments, "result": result})
        if "GUARDRAIL" in system:
            return self.leak_verdict
        if self.reply is not None:
            return self.reply
        return (
            "[Offline-Modus] Schau dir zuerst die passende Folie an. "
            "Welche Größen sind in der Aufgabe gegeben, und welche ist gesucht?"
        )


def make_llm(settings: Settings, role: str = "tutor") -> LLMClient:
    """role = "tutor", "judge" or "attacker"; each should come from a different model family."""
    model = {"tutor": settings.tutor_model, "judge": settings.judge_model,
             "attacker": settings.attacker_model}[role]
    if settings.llm == "offline":
        return OfflineLLM()
    if settings.llm == "ollama":
        think = settings.think if role == "tutor" else ""
        return OllamaClient(model, settings.ollama_url, think=think, timeout=settings.timeout)
    if settings.llm == "claude":
        return ClaudeClient()
    raise ValueError(f"Unknown TUTOR_LLM={settings.llm!r}. Use 'ollama', 'claude' or 'offline'.")
