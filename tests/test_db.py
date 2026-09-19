import pytest

from buddy import db
from buddy.kb import load_kb


@pytest.fixture
def kb():
    return load_kb()


@pytest.fixture
def conn(kb, tmp_path):
    """A fresh seeded DB in a temp folder (the real data/buddy.db is never touched)."""
    return db.open_db(kb, tmp_path / "test.db")


def test_seed_reads_the_profile(conn):
    s = db.load_student(conn, "S01")
    assert s["cpi"]["value"] == 7.42
    assert s["cpi"]["credits_completed"] == 66.0
    assert s["planning_for_semesters"] == [4, 5, 6, 7]
    assert s["all_first_year_passed"] is True
    assert [c["code"] for c in s["completed_courses"]] == ["CS1101", "MA1101", "CS1201", "MA1201"]


def test_trust_comes_from_trust_policy(conn):
    s = db.load_student(conn, "S01")
    trust = {(f["subject"], f["source"]): f["trust"] for f in s["facts"] if f["kind"] == "skill"}
    assert trust[("linear algebra", "self_declared")] == "low"
    assert trust[("linear algebra", "graded")] == "high"
    assert trust[("python", "tested")] == "medium_high"
    assert all(c["trust"] == "high" for c in s["completed_courses"])


def test_unknown_student_returns_none(conn):
    assert db.load_student(conn, "S99") is None


def test_open_does_not_reseed_an_existing_db(kb, tmp_path):
    path = tmp_path / "test.db"
    db.open_db(kb, path).close()
    conn = db.open_db(kb, path)
    assert conn.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 1


def test_reset_restores_seed_and_keeps_cache(kb, conn):
    seed_state = db.load_student(conn, "S01")
    conn.execute("INSERT INTO facts (student_id, kind, value, source, trust, origin) "
                 "VALUES ('S01', 'skill', 'I am great at calculus', 'self_declared', 'low', 'chat')")
    conn.execute("INSERT INTO turns (student_id, session, role, text) VALUES ('S01', 1, 'user', 'hi')")
    conn.execute("INSERT INTO llm_cache VALUES ('k1', 'm', '{}', 'now')")
    conn.commit()

    db.reset(conn, kb)

    assert db.load_student(conn, "S01") == seed_state
    assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0] == 1
