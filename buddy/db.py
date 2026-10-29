"""Long-term memory in SQLite (data/buddy.db).

The KB stays in the JSON files (read-only institute data). This database holds
only what we remember about the student: profile facts with source and trust,
conversation turns, a rolling summary, saved plans, and the LLM response cache.
"""
import json
import sqlite3
from pathlib import Path

from buddy.kb import DATA_DIR

DB_PATH = DATA_DIR / "buddy.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id TEXT PRIMARY KEY, name TEXT, programme TEXT, department TEXT,
    cpi REAL, cpi_after_sem INTEGER, credits_completed REAL, cpi_source TEXT, cpi_trust TEXT,
    semesters_completed TEXT, planning_semesters TEXT, all_first_year_passed INTEGER
);
CREATE TABLE IF NOT EXISTS completed_courses (
    student_id TEXT, code TEXT, semester INTEGER, grade TEXT, source TEXT, trust TEXT
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY, student_id TEXT,
    kind TEXT,            -- skill | goal | preference | request | constraint
    subject TEXT,         -- e.g. 'linear algebra' for a skill fact
    value TEXT, source TEXT, trust TEXT, date TEXT,
    origin TEXT,          -- seed | chat
    quote TEXT,           -- the student's own words, for facts learned in chat
    created_at TEXT,
    verified INTEGER DEFAULT 1   -- 0 = a self-reported score (stored as 'tested' but not checked)
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY, student_id TEXT, session INTEGER,
    role TEXT, text TEXT, intent TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS summary (
    student_id TEXT PRIMARY KEY, text TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS plans (
    id INTEGER PRIMARY KEY, student_id TEXT, input_hash TEXT,
    plan_json TEXT, checks_json TEXT, created_at TEXT, is_current INTEGER
);
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY, model TEXT, response_json TEXT, created_at TEXT
);
"""

# Tables wiped by reset. llm_cache is kept: cached replies are not student state.
STUDENT_TABLES = ["students", "completed_courses", "facts", "turns", "summary", "plans"]


def trust_for(source, kb):
    """Trust is assigned by code from trust_policy, never by the LLM."""
    return kb["profile"]["trust_policy"][source]["trust"]


class DBError(Exception):
    """The database file is damaged; `python -m buddy reset` rebuilds it."""


def connect(path=DB_PATH):
    try:
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        have = {r["name"] for r in conn.execute("PRAGMA table_info(facts)")}
        for column in ("quote TEXT", "created_at TEXT", "verified INTEGER DEFAULT 1"):   # older databases
            if column.split()[0] not in have:
                conn.execute(f"ALTER TABLE facts ADD COLUMN {column}")
        return conn
    except sqlite3.DatabaseError as e:
        raise DBError(f"{path} is damaged or not a database ({e}). "
                      f"Run `python -m buddy reset` to rebuild it from the seed files.")


def rebuild(kb, path=DB_PATH):
    """For reset: if the file is damaged, delete it and start again from the seed."""
    try:
        return open_db(kb, path)
    except DBError:
        Path(path).unlink(missing_ok=True)
        return open_db(kb, path)


def open_db(kb, path=DB_PATH):
    """Open the DB at startup; seed it from the JSON if it is empty."""
    conn = connect(path)
    try:
        empty = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 0
    except sqlite3.DatabaseError as e:
        raise DBError(f"{path} is damaged ({e}). Run `python -m buddy reset` to rebuild it from the seed files.")
    if empty:
        seed(conn, kb)
    return conn


def reset(conn, kb):
    """Restore the original seed state."""
    for table in STUDENT_TABLES:
        conn.execute(f"DELETE FROM {table}")
    seed(conn, kb)


def seed(conn, kb):
    p = kb["profile"]
    s = p["student"]
    sid = s["id"]
    conn.execute(
        "INSERT INTO students VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (sid, s["name"], s["programme"], s["department"],
         s["cpi"]["value"], s["cpi"]["after_semester"], s["cpi"]["credits_completed"],
         s["cpi"]["source"], trust_for(s["cpi"]["source"], kb),
         json.dumps(s["semesters_completed"]), json.dumps(s["planning_for_semesters"]),
         int(p["other_completed"]["all_first_year_passed"])))

    for c in p["completed_courses"]:
        conn.execute("INSERT INTO completed_courses VALUES (?,?,?,?,?,?)",
                     (sid, c["code"], c["semester"], c["grade"], c["source"], trust_for(c["source"], kb)))

    facts = []
    for skill in p["skill_evidence"]:
        for f in skill["facts"]:
            facts.append(("skill", skill["skill"], f["value"], f["source"], f["date"]))
    facts.append(("goal", "goal", p["goal"]["value"], p["goal"]["source"], None))
    for pref in p["preferences"]:
        facts.append(("preference", None, pref["value"], pref["source"], None))
    facts.append(("request", None, p["request"]["text"], p["request"]["source"], None))
    facts.append(("constraint", "committed_core", p["committed_core"]["note"],
                  p["committed_core"]["source"], None))
    for kind, subject, value, source, date in facts:
        conn.execute(
            "INSERT INTO facts (student_id, kind, subject, value, source, trust, date, origin) "
            "VALUES (?,?,?,?,?,?,?, 'seed')",
            (sid, kind, subject, value, source, trust_for(source, kb), date))
    conn.commit()


def load_student(conn, student_id):
    """Everything the planner knows about a student, read from memory (not the JSON)."""
    row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
    if row is None:
        return None
    completed = conn.execute(
        "SELECT code, semester, grade, source, trust FROM completed_courses "
        "WHERE student_id = ? ORDER BY semester, code", (student_id,)).fetchall()
    facts = conn.execute(
        "SELECT kind, subject, value, source, trust, date, origin, quote, created_at, verified FROM facts "
        "WHERE student_id = ? ORDER BY id", (student_id,)).fetchall()
    return {
        "id": row["id"], "name": row["name"], "programme": row["programme"],
        "department": row["department"],
        "cpi": {"value": row["cpi"], "after_semester": row["cpi_after_sem"],
                "credits_completed": row["credits_completed"],
                "source": row["cpi_source"], "trust": row["cpi_trust"]},
        "semesters_completed": json.loads(row["semesters_completed"]),
        "planning_for_semesters": json.loads(row["planning_semesters"]),
        "all_first_year_passed": bool(row["all_first_year_passed"]),
        "completed_courses": [dict(c) for c in completed],
        "facts": [dict(f) for f in facts],
    }


def save_plan(conn, plan):
    """Store the plan as the student's current plan, unless the same inputs are already current."""
    sid = plan["student_id"]
    cur = conn.execute("SELECT input_hash FROM plans WHERE student_id = ? AND is_current = 1", (sid,)).fetchone()
    if cur and cur["input_hash"] == plan["input_hash"]:
        return False
    conn.execute("UPDATE plans SET is_current = 0 WHERE student_id = ?", (sid,))
    conn.execute("INSERT INTO plans (student_id, input_hash, plan_json, checks_json, created_at, is_current) "
                 "VALUES (?, ?, ?, ?, datetime('now'), 1)",
                 (sid, plan["input_hash"], json.dumps(plan), json.dumps(plan["checks"])))
    conn.commit()
    return True


def current_plan(conn, student_id):
    row = conn.execute("SELECT plan_json FROM plans WHERE student_id = ? AND is_current = 1",
                       (student_id,)).fetchone()
    return json.loads(row["plan_json"]) if row else None


# --- facts learned in chat ------------------------------------------------------

def add_learned_fact(conn, kb, student_id, kind, subject, value, source, quote, verified=True):
    """Append (never replace) a fact from chat. Trust comes from trust_policy; graded facts are never touched."""
    if source not in ("self_declared", "tested"):
        raise ValueError(f"chat can only add self_declared or tested facts, not {source!r}")
    conn.execute(
        "INSERT INTO facts (student_id, kind, subject, value, source, trust, date, origin, quote, created_at, "
        "verified) VALUES (?, ?, ?, ?, ?, ?, date('now'), 'chat', ?, datetime('now'), ?)",
        (student_id, kind, subject, value, source, trust_for(source, kb), quote, int(verified)))
    conn.commit()


# --- conversation memory -------------------------------------------------------

SUMMARY_EVENTS = 8      # the rolling summary keeps the last N decisions/events


def new_session(conn, student_id):
    row = conn.execute("SELECT MAX(session) FROM turns WHERE student_id = ?", (student_id,)).fetchone()
    return (row[0] or 0) + 1


def add_turn(conn, student_id, session, role, text, intent=None):
    conn.execute("INSERT INTO turns (student_id, session, role, text, intent, created_at) "
                 "VALUES (?, ?, ?, ?, ?, datetime('now'))", (student_id, session, role, text, intent))
    conn.commit()


def recent_turns(conn, student_id, n):
    rows = conn.execute("SELECT role, text, intent FROM turns WHERE student_id = ? ORDER BY id DESC LIMIT ?",
                        (student_id, n)).fetchall()
    return [dict(r) for r in reversed(rows)]


def session_turns(conn, student_id, session, role="student"):
    """All turns of one session, oldest first (every turn is stored with its session number)."""
    rows = conn.execute("SELECT text, intent FROM turns WHERE student_id = ? AND session = ? AND role = ? "
                        "ORDER BY id", (student_id, session, role)).fetchall()
    return [dict(r) for r in rows]


def summary_events(conn, student_id):
    """Events: {session, kind (plan | wellbeing | other), recall (for the greeting), detail (for the LLM)}."""
    row = conn.execute("SELECT text FROM summary WHERE student_id = ?", (student_id,)).fetchone()
    if not row or not row["text"]:
        return []
    try:
        return json.loads(row["text"])
    except json.JSONDecodeError:      # summary from an older version (plain lines): start fresh
        return []


def add_summary_event(conn, student_id, event):
    """The rolling summary is written by code: one event per handled turn, last N kept."""
    events = (summary_events(conn, student_id) + [event])[-SUMMARY_EVENTS:]
    conn.execute("INSERT OR REPLACE INTO summary VALUES (?, ?, datetime('now'))", (student_id, json.dumps(events)))
    conn.commit()
