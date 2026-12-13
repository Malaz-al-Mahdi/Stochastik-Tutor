"""Wire the three packages together. UI, CLI and evaluation all start here."""

from __future__ import annotations

from .config import Settings, get_settings
from .dialog.tutor import Tutor
from .guardrail.guardrail import Guardrail
from .llm import LLMClient, make_llm
from .retrieval.ingest import load_corpus
from .retrieval.retriever import BM25Retriever


def build_tutor(settings: Settings | None = None, tutor_llm: LLMClient | None = None,
                judge_llm: LLMClient | None = None) -> Tutor:
    settings = settings or get_settings()
    tutor_llm = tutor_llm or make_llm(settings, role="tutor")
    if settings.use_judge:
        judge_llm = judge_llm or make_llm(settings, role="judge")
    else:
        judge_llm = None
    retriever = BM25Retriever(load_corpus(settings.data_dir))  # Paket A: swap in HybridRetriever
    return Tutor(retriever, tutor_llm, Guardrail(judge_llm), top_k=settings.top_k)
