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
