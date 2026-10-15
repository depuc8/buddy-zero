import json

from buddy import db
from buddy.explain import TEMPLATES
from buddy.planner import plan_for
from buddy.rules import check_plan, failed_ids, hard_ok


def by_code(plan):
    return {(i["code"], i["slot"]): i for i in plan["items"]}


def test_s01_plan_passes_all_hard_rules(student, kb):
    plan = plan_for(student, kb)
    assert hard_ok(plan["checks"])
    assert failed_ids(plan["checks"], "soft") == []


def test_same_input_same_plan(student, kb):
    a, b = plan_for(student, kb), plan_for(student, kb)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["input_hash"] == b["input_hash"]


def test_expected_s01_choices(student, kb):
    plan = plan_for(student, kb)
    slots = {(i["semester"], i["slot"]): i["code"] for i in plan["items"] if i["slot"] != "self-study"}
    assert slots[(4, "IDE-I")] == "CS2207"
    assert slots[(5, "IDE-II")] == "CS3106"
    assert slots[(7, "IDE-III")] == "CS4113"
    assert "AVOIDS_OVERLAP:MA2206" in by_code(plan)[("CS2207", "IDE-I")]["reasons"]
    assert not any(i["slot"] == "overload" for i in plan["items"])


def test_completed_and_unavailable_never_planned_for_credit(student, kb):
    plan = plan_for(student, kb)
    credit_codes = {i["code"] for i in plan["items"] if i["slot"] != "self-study"}
    done = {c["code"] for c in student["completed_courses"]}
    assert not credit_codes & done
    assert "MA2203" not in credit_codes
    assert {s["code"] for s in plan["skips"]} >= done
    assert any(n["code"] == "MA2203" for n in plan["not_possible"])


def test_self_study_revises_gaps_from_graded_course(student, kb):
    plan = plan_for(student, kb)
    study = [i for i in plan["items"] if i["slot"] == "self-study"]
    assert [(i["code"], i["reasons"][0]) for i in study] == [
        ("MA1101", "REVISES:linear algebra"), ("MA1201", "REVISES:probability and statistics")]
    assert all("HOURS:3" in i["reasons"] for i in study)


def test_cs3103_request_is_refused_with_reasons_and_options(student, kb):
    plan = plan_for(student, kb)
    req = plan["not_possible"][0]
    assert (req["code"], req["semester"], req["requested"]) == ("CS3103", 4, True)
    assert req["reasons"] == ["KB_NOT_OFFERED", "R4_OVERLOAD"]
    assert req["alternatives"] == ["COVERED_BY:ME3101", "IF_SPI:8.62:7", "IF_SPI_APPROVAL:9.82:5"]


def test_what_if_cpi_8_1_unlocks_overload(student, kb):
    plan = plan_for(student, kb, cpi=8.1)
    assert hard_ok(plan["checks"])
    over = [(i["semester"], i["code"]) for i in plan["items"] if i["slot"] == "overload"]
    # CS3103 goes to Sem 7: Sem 5 would need DAPC approval (R6) and sits beside ME3101, which it overlaps
    assert over == [(6, "CS3202"), (7, "CS3103")]
    cs3103 = by_code(plan)[("CS3103", "overload")]
    assert {"REQUESTED", "OVERLAPS:ME3101", "EARLIER_WITH_APPROVAL:5", "EARLIER_BESIDE_OVERLAP:5",
            "WEAK_BACKGROUND:MA1201"} <= set(cs3103["reasons"])
    assert {"code": "CS2103", "title": "Artificial Intelligence Concepts",
            "reasons": ["REPEATS:ME3101"]} in plan["skips"]
    assert failed_ids(plan["checks"], "soft") == []          # no R6 approval needed any more
    assert plan["unlock"] == []


def test_requested_overload_goes_to_sem_5_if_that_is_the_only_option(student, kb):
    kb["courses"]["CS3103"]["offered_in"]["semesters"] = [5]
    plan = plan_for(student, kb, cpi=8.1)
    assert (5, "CS3103") in [(i["semester"], i["code"]) for i in plan["items"] if i["slot"] == "overload"]
    assert failed_ids(plan["checks"], "soft") == ["R6_COURSE_COUNT"]


def test_plan_changes_when_policy_changes(student, kb):
    kb["policy"]["skill_levels"]["graded"]["gap_max_grade_point"] = 4   # CD and CC are no longer gaps
    plan = plan_for(student, kb)
    # Graded (high trust) now says "ok" for both, and it outranks the 45% quiz.
    assert plan["diagnosis"]["gaps"] == []
    assert not any(i["slot"] == "self-study" for i in plan["items"])


def test_every_reason_code_has_a_template(student, kb):
    for cpi in (None, 8.1):
        plan = plan_for(student, kb, cpi)
        for entry in plan["items"] + plan["skips"]:
            for r in entry["reasons"]:
                assert r.split(":")[0] in TEMPLATES, r
        for n in plan["not_possible"]:
            for r in n["alternatives"]:
                assert r.split(":")[0] in TEMPLATES, r


def test_items_cite_sources_and_recheck_clean(student, kb):
    plan = plan_for(student, kb)
    assert all(i["sources"] for i in plan["items"])
    assert hard_ok(check_plan(plan["items"], student, kb, 7.42))


def test_saved_plan_is_reused_for_same_inputs(conn, student, kb):
    plan = plan_for(student, kb)
    assert db.save_plan(conn, plan) is True
    assert db.save_plan(conn, plan) is False
    assert db.current_plan(conn, "S01")["items"] == plan["items"]


def reasons_of(plan, code):
    return next(i["reasons"] for i in plan["items"] if i["code"] == code and i["slot"] != "self-study")


def test_one_weak_match_only_helps_with_a_gap(student, kb):
    plan = plan_for(student, kb)
    assert "CLOSES_GAP:probability and statistics" not in reasons_of(plan, "ME2204")
    assert "HELPS_WITH_GAP:probability and statistics" in reasons_of(plan, "ME2204")
    assert "HELPS_WITH_GAP:linear algebra" in reasons_of(plan, "ME3105")
    assert "HELPS_WITH_GAP:probability and statistics" in reasons_of(plan, "CS4113")
    assert "CLOSES_GAP:probability and statistics" in reasons_of(plan, "CS2207")   # 2+ matching topics


def test_closes_threshold_comes_from_policy(student, kb):
    kb["policy"]["gap_match"]["closes_min_topics"] = 1
    assert "CLOSES_GAP:probability and statistics" in reasons_of(plan_for(student, kb), "ME2204")


def test_helps_with_gap_template_never_says_closes(student, kb):
    from buddy.explain import template_why
    me2204 = next(i for i in plan_for(student, kb)["items"] if i["code"] == "ME2204")
    text = template_why(me2204, kb, student)
    assert "touches on probability and statistics" in text and "clos" not in text.lower()


def test_self_study_lists_the_matching_syllabus_topics(student, kb):
    plan = plan_for(student, kb)
    study = {i["code"]: i["topics"] for i in plan["items"] if i["slot"] == "self-study"}
    assert study["MA1101"] == ["vector spaces and linear transformations",
                               "matrix algebra (rank, inverse, linear systems)",
                               "eigenvalues, eigenvectors and diagonalization"]
    assert "ordinary differential equations" not in study["MA1201"]
    skip = next(s for s in plan["skips"] if s["code"] == "MA1101")
    assert skip["reasons"] == ["REVISED_IN_SELF_STUDY"]


def test_fixed_text_does_not_overclaim(student, kb):
    from buddy.explain import TEMPLATES, conflict_notice
    from buddy.render import render_plan
    plan = plan_for(student, kb)
    text = render_plan(plan, student, kb) + " ".join(TEMPLATES.values())
    text += conflict_notice(plan["diagnosis"]["conflicts"][0])
    for phrase in ("in depth", "close it", "masters", "fully covers"):
        assert phrase not in text.lower(), phrase
    assert "It covers several probability and statistics topics, one of your gaps." in text


def test_ide_ii_wording_is_the_fixed_slot_note(student, kb):
    from buddy.explain import template_why
    cs3106 = next(i for i in plan_for(student, kb)["items"] if i["code"] == "CS3106")
    text = template_why(cs3106, kb, student)
    assert text.startswith("No ML-related IDE-II is available to you: the CSE IDE-II is Computer Graphics")
    assert "(CUR p.44)" in text and "only IDE-II" not in text
