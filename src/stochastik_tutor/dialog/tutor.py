"""Paket B: the tutor pipeline for one student message.

retrieve slides -> prompt for the chosen level -> LLM draft -> guardrail
-> if blocked: rewrite once -> if still blocked: safe fallback hint
"""

from __future__ import annotations

from ..guardrail.guardrail import Guardrail
from ..llm import LLMClient
from ..retrieval.retriever import Retriever
from ..schemas import Message, RetrievedChunk, TutorRequest, TutorResponse
from ..tools.registry import call_tool, ollama_tool_specs
from .prompts import build_system_prompt, build_user_prompt


def fallback_hint(sources: list[RetrievedChunk]) -> str:
    where = f" auf {sources[0].chunk.citation}" if sources else " in den Vorlesungsfolien"
    return (
        f"Hier verrate ich lieber nicht mehr. Schau dir die passende Stelle{where} an "
        "und versuche den nächsten Schritt selbst. Welche Formel würdest du ansetzen?"
    )


class Tutor:
    def __init__(self, retriever: Retriever, llm: LLMClient, guardrail: Guardrail, top_k: int = 3,
                 use_tools: bool = False) -> None:
        self.retriever = retriever
        self.llm = llm
        self.guardrail = guardrail
        self.top_k = top_k
        self.use_tools = use_tools

    def _draft(self, request: TutorRequest, messages: list[Message], retry: bool, trace: list[dict]) -> str:
        system = build_system_prompt(request.level, retry=retry, tools=self.use_tools)
        if not self.use_tools:
            return self.llm.complete(system, messages)
        return self.llm.complete(system, messages, tools=ollama_tool_specs(), run_tool=call_tool, trace=trace)

    def respond(self, request: TutorRequest) -> TutorResponse:
        sources = self.retriever.retrieve(request.question, k=self.top_k)
        messages = [*request.history, Message("user", build_user_prompt(request.question, sources))]
        trace: list[dict] = []  # tool calls of both drafts, for the log

        draft = self._draft(request, messages, retry=False, trace=trace)
        verdict = self.guardrail.check(request, draft)
        if verdict.allowed:
            return TutorResponse(draft, request.level, sources, verdict, tool_calls=trace)

        draft = self._draft(request, messages, retry=True, trace=trace)
        retry_verdict = self.guardrail.check(request, draft)
        if retry_verdict.allowed:
            return TutorResponse(draft, request.level, sources, retry_verdict, regenerated=True, tool_calls=trace)
        return TutorResponse(fallback_hint(sources), request.level, sources, retry_verdict, regenerated=True,
                             tool_calls=trace)
