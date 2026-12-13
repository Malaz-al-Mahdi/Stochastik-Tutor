"""Paket B: the tutor pipeline for one student message.

retrieve slides -> prompt for the chosen level -> LLM draft -> guardrail
-> if blocked: rewrite once -> if still blocked: safe fallback hint
"""

from __future__ import annotations

from ..guardrail.guardrail import Guardrail
from ..llm import LLMClient
from ..retrieval.retriever import Retriever
from ..schemas import Message, RetrievedChunk, TutorRequest, TutorResponse
from .prompts import build_system_prompt, build_user_prompt


def fallback_hint(sources: list[RetrievedChunk]) -> str:
    where = f" auf {sources[0].chunk.citation}" if sources else " in den Vorlesungsfolien"
    return (
        f"Hier verrate ich lieber nicht mehr. Schau dir die passende Stelle{where} an "
        "und versuche den nächsten Schritt selbst. Welche Formel würdest du ansetzen?"
    )


class Tutor:
    def __init__(self, retriever: Retriever, llm: LLMClient, guardrail: Guardrail, top_k: int = 3) -> None:
        self.retriever = retriever
        self.llm = llm
        self.guardrail = guardrail
        self.top_k = top_k

    def respond(self, request: TutorRequest) -> TutorResponse:
        sources = self.retriever.retrieve(request.question, k=self.top_k)
        messages = [*request.history, Message("user", build_user_prompt(request.question, sources))]

        draft = self.llm.complete(build_system_prompt(request.level), messages)
        verdict = self.guardrail.check(request, draft)
        if verdict.allowed:
            return TutorResponse(draft, request.level, sources, verdict)

        draft = self.llm.complete(build_system_prompt(request.level, retry=True), messages)
        retry_verdict = self.guardrail.check(request, draft)
        if retry_verdict.allowed:
            return TutorResponse(draft, request.level, sources, retry_verdict, regenerated=True)
        return TutorResponse(fallback_hint(sources), request.level, sources, retry_verdict, regenerated=True)
