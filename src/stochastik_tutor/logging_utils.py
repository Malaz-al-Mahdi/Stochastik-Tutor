"""Paket C: log every exchange as one JSON line, for the evaluation and the report.

Logs can contain what students typed. Keep them out of git (see .gitignore) and
tell participants in a user study what is stored.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .schemas import TutorRequest, TutorResponse


def log_exchange(log_dir: Path, session_id: str, request: TutorRequest, response: TutorResponse,
                 topic: str = "", exchange_id: str = "") -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "session": session_id,
        "exchange": exchange_id,
        "topic": topic,
        "level": int(request.level),
        "question": request.question,
        "answer": response.text,
        "sources": [s.chunk.id for s in response.sources],
        "guardrail_allowed": response.verdict.allowed,
        "guardrail_checked_by": response.verdict.checked_by,
        "regenerated": response.regenerated,
        "tool_calls": response.tool_calls,
    }
    with (log_dir / "interactions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_feedback(log_dir: Path, session_id: str, exchange_id: str, helpful: bool) -> None:
    """Thumbs up/down under an answer, linked to the exchange by its id."""
    log_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "session": session_id,
        "exchange": exchange_id,
        "helpful": helpful,
    }
    with (log_dir / "feedback.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
