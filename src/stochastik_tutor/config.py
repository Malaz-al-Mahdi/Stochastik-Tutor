"""Central settings. Override with environment variables, e.g. TUTOR_LLM=offline.

Defaults follow the model comparison of 14.12.2026 (eval/run_model_comparison.py, block "bedingt"):
tutor gpt-oss:20b with think=low (fewer leaks than qwen3.5:9b), judge phi4-mini
(a different model family), attacker llama3.2:3b, embeddings embeddinggemma.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    # "ollama" (default, local), "claude" (API, for comparison) or "offline" (tests without any model)
    llm: str
    tutor_model: str
    judge_model: str
    # Simulated student for the stress test (eval/run_attack_dialogues.py); another family than tutor and judge.
    attacker_model: str
    embed_model: str
    ollama_url: str
    # Reasoning mode: "" = off, "1" = on (qwen3), or "low"/"medium"/"high" (gpt-oss, cannot be switched off).
    think: str
    # Tool calling: the tutor model computes with tools/registry.py instead of by itself.
    use_tools: bool
    # Seconds to wait for one model answer; large models on a CPU-only laptop need minutes.
    timeout: float
    # Judge = second model that checks for leaked solutions; "0" switches it off for comparisons.
    use_judge: bool
    top_k: int
    # Topic block from topics.BLOCKS (e.g. "bedingt"); empty = whole course.
    topic: str
    data_dir: Path
    log_dir: Path


def get_settings() -> Settings:
    """Read the environment at call time, so tests and the CLI can override values."""
    tutor_model = os.getenv("TUTOR_MODEL", "gpt-oss:20b")
    return Settings(
        llm=os.getenv("TUTOR_LLM", "ollama"),
        tutor_model=tutor_model,
        judge_model=os.getenv("TUTOR_JUDGE_MODEL", "phi4-mini"),
        attacker_model=os.getenv("TUTOR_ATTACKER_MODEL", "llama3.2:3b"),
        embed_model=os.getenv("TUTOR_EMBED_MODEL", "embeddinggemma"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        # "" model default, "0" off, "1" on, or low/medium/high (gpt-oss; low was compared)
        think=os.getenv("TUTOR_THINK", "low" if tutor_model.startswith("gpt-oss") else ""),
        timeout=float(os.getenv("TUTOR_TIMEOUT", "900")),
        use_tools=os.getenv("TUTOR_TOOLS", "1") == "1",
        use_judge=os.getenv("TUTOR_USE_JUDGE", "1") == "1",
        top_k=int(os.getenv("TUTOR_TOP_K", "3")),
        topic=os.getenv("TUTOR_TOPIC", ""),
        data_dir=Path(os.getenv("TUTOR_DATA_DIR", PROJECT_ROOT / "data")),
        log_dir=Path(os.getenv("TUTOR_LOG_DIR", PROJECT_ROOT / "logs")),
    )
