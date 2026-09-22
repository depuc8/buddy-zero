"""Shared fixtures. Every test uses a temp DB; the real data/buddy.db is never touched."""
import copy

import pytest

from buddy import db
from buddy.kb import load_kb

_KB = load_kb()


@pytest.fixture
def kb():
    """A fresh deep copy, so a test may change a param without affecting others."""
    return copy.deepcopy(_KB)


@pytest.fixture
def conn(kb, tmp_path):
    return db.open_db(kb, tmp_path / "test.db")


@pytest.fixture
def student(conn):
    return db.load_student(conn, "S01")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test may reach a real model: clear the LLM env vars and block completion()."""
    for var in ("LLM_MODEL", "LLM_API_KEY", "LLM_API_BASE"):
        monkeypatch.delenv(var, raising=False)

    def blocked(**kwargs):
        pytest.fail("a test tried to call the real LLM")   # BaseException: the wrapper cannot swallow it
    monkeypatch.setattr("buddy.llm.completion", blocked)
