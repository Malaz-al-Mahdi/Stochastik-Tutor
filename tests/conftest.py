import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Tests never call a real model and never write into logs/."""
    monkeypatch.setenv("TUTOR_LLM", "offline")
    monkeypatch.setenv("TUTOR_LOG_DIR", str(tmp_path / "logs"))
