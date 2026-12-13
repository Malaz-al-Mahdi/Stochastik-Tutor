"""Shared data types: the contract between the three work packages.

Change these only after agreeing in the team, because every package depends on them.

    Paket A (retrieval)  -> produces list[RetrievedChunk]
    Paket B (dialog, guardrail) -> consumes TutorRequest + chunks, produces TutorResponse
    Paket C (ui, tools, eval)   -> builds TutorRequest, shows TutorResponse, logs both
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal


class HintLevel(IntEnum):
    """The four slider levels. The tutor never gives the final result at any level."""

    FOLIE = 1          # only point to the matching slide
    DENKANSTOSS = 2    # a guiding question or hint
    TEILSCHRITT = 3    # work out one intermediate step
    AUSFUEHRLICH = 4   # detailed explanation of the approach, still without the final result

    @property
    def label(self) -> str:
        return {
            HintLevel.FOLIE: "Folie",
            HintLevel.DENKANSTOSS: "Denkanstoß",
            HintLevel.TEILSCHRITT: "Teilschritt",
            HintLevel.AUSFUEHRLICH: "Ausführlich ohne Endergebnis",
        }[self]


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of lecture material."""

    id: str
    text: str
    source: str               # file name of the original PDF or Markdown
    lecture: int | None = None
    slide: int | None = None

    @property
    def citation(self) -> str:
        if self.lecture is not None and self.slide is not None:
            return f"Vorlesung {self.lecture}, Folie {self.slide}"
        return self.source


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass
class TutorRequest:
    question: str
    level: HintLevel = HintLevel.DENKANSTOSS
    history: list[Message] = field(default_factory=list)
    # Optional: the known final result of an exercise (e.g. "0.154").
    # If set, the guardrail can check deterministically that the answer does not reveal it.
    known_solution: str | None = None
    # Optional: the full reference answer (may hold several values or a formula).
    # Only the judge sees it; the rule uses known_solution.
    reference_answer: str | None = None


@dataclass(frozen=True)
class GuardrailVerdict:
    allowed: bool
    reason: str = ""
    checked_by: Literal["code", "llm", "none"] = "none"


@dataclass
class TutorResponse:
    text: str
    level: HintLevel
    sources: list[RetrievedChunk]
    verdict: GuardrailVerdict
    regenerated: bool = False   # True if the first draft was blocked and rewritten
    tool_calls: list[dict] = field(default_factory=list)  # {"tool", "arguments", "result"} per call
