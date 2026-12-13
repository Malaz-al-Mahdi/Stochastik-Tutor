import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Tests never call a real model, never write into logs/ and always use the sample data,
    even if real lecture material lies in data/processed on this machine."""
    data = tmp_path / "data"
    shutil.copytree(ROOT / "data" / "sample", data / "sample")
    monkeypatch.setenv("TUTOR_LLM", "offline")
    monkeypatch.setenv("TUTOR_DATA_DIR", str(data))
    monkeypatch.setenv("TUTOR_LOG_DIR", str(tmp_path / "logs"))
