"""Load the evaluation sets: the public files in eval/ plus the local course files in eval/private/.

eval/private/ is not in the repository (public repo, solutions to current homework).
Without it, everything runs on our own example tasks only.
"""

from __future__ import annotations

import json
from pathlib import Path

EVAL = Path(__file__).resolve().parent
PRIVATE = EVAL / "private"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_set(name: str) -> list[dict]:
    """eval/<name> plus eval/private/<name> if it exists."""
    rows = load_jsonl(EVAL / name)
    if (PRIVATE / name).exists():
        rows += load_jsonl(PRIVATE / name)
    return rows


def load_tasks() -> dict[str, dict]:
    return {task["id"]: task for task in load_set("tasks.jsonl")}
