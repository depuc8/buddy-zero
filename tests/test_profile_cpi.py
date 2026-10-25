import pytest

from buddy import cpi
from buddy.profile import diagnose


def skill(diag, name):
    return next(s for s in diag["skills"] if s["skill"] == name)


def test_graded_beats_self_declared_for_linear_algebra(student, kb):
    la = skill(diagnose(student, kb), "linear algebra")
    assert la["level"] == "gap"
    assert la["decided_by"] == "graded"
    assert la["status"] == "conflict"
    assert la["overruled"][0]["value"] == "I'm strong in linear algebra"


def test_probability_is_a_consistent_gap(student, kb):
    p = skill(diagnose(student, kb), "probability and statistics")
    assert (p["level"], p["status"], p["decided_by"]) == ("gap", "consistent", "graded")


def test_python_claim_confirmed_by_test(student, kb):
    p = skill(diagnose(student, kb), "python")
    assert (p["level"], p["status"], p["decided_by"]) == ("strength", "confirmed", "tested")


def test_ml_self_declared_only_is_unverified(student, kb):
    d = diagnose(student, kb)
    assert skill(d, "machine learning")["level"] == "unverified"
    assert d["unverified"] == ["machine learning"]


def test_summary_lists(student, kb):
    d = diagnose(student, kb)
    assert d["gaps"] == ["linear algebra", "probability and statistics"]
    assert d["strengths"] == ["python", "programming fundamentals and data structures"]
    assert [c["skill"] for c in d["conflicts"]] == ["linear algebra"]
    assert d["goal_needs"] == ["machine learning", "linear algebra", "probability and statistics", "python"]
    assert d["self_study_hours"] == 6


def test_thresholds_come_from_policy(student, kb):
    kb["policy"]["skill_levels"]["graded"]["gap_max_grade_point"] = 4   # CD (5) is no longer a gap
    assert skill(diagnose(student, kb), "linear algebra")["level"] == "ok"


@pytest.mark.parametrize("credits, expected", [(21.0, 9.82), (41.5, 8.92), (62.0, 8.62)])
def test_spi_needed_matches_hand_calculation(credits, expected):
    assert cpi.spi_needed(7.42, 66.0, credits, 8.0) == expected


def test_spi_9_82_really_reaches_8_after_rounding():
    assert cpi.cpi_after(7.42, 66.0, 9.82, 21.0) == 8.0


def test_unlock_table(kb):
    rows = cpi.unlock_table(7.42, 66.0, kb, [4, 5, 6, 7])
    assert [(r["semesters"], r["spi_needed"], r["unlocks_overload_in"]) for r in rows] == [
        ([4], 9.82, 5), ([4, 5], 8.92, 6), ([4, 5, 6], 8.62, 7)]
    assert all(r["possible"] for r in rows)


def test_unlock_table_follows_r4_params(kb):
    kb["rules"]["R4_OVERLOAD"]["params"]["min_cpi"] = 8.5
    rows = cpi.unlock_table(7.42, 66.0, kb, [4, 5, 6, 7])
    assert rows[0]["spi_needed"] > 10 and not rows[0]["possible"]


def test_graded_evidence_text_follows_completed_courses(student, kb):
    la = skill(diagnose(student, kb), "linear algebra")
    graded = next(e for e in la["evidence"] if e["source"] == "graded")
    assert graded["value"] == "MA1101 grade CD (5/10)"
    next(c for c in student["completed_courses"] if c["code"] == "MA1101")["grade"] = "AA"
    la = skill(diagnose(student, kb), "linear algebra")
    assert next(e for e in la["evidence"] if e["source"] == "graded")["value"] == "MA1101 grade AA (10/10)"
    assert la["level"] == "strength" and la["status"] == "confirmed"
    prog = skill(diagnose(student, kb), "programming fundamentals and data structures")
    assert prog["evidence"][0]["value"] == "CS1101 grade AB (9/10), CS1201 grade BB (8/10)"


@pytest.mark.parametrize("target, spis, possible", [
    (8.0, [9.82, 8.92, 8.62, 8.46], [True, True, True, True]),
    (8.5, [11.89, 10.22, 9.65, 9.36], [False, False, True, True]),
])
def test_target_table_any_target(kb, target, spis, possible):
    rows = cpi.target_table(7.42, 66.0, kb, [4, 5, 6, 7], target)
    assert [r["spi_needed"] for r in rows] == spis
    assert [r["possible"] for r in rows] == possible
    assert [r["max_cpi"] for r in rows] == [8.04, 8.42, 8.67, 8.86]      # all 10s from now on
    assert [r["by_end_of"] for r in rows] == [4, 5, 6, 7]
