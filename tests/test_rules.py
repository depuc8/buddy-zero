"""Each bad plan must fail the checker with the right rule id."""
import pytest

from buddy.rules import check_plan, failed_ids, hard_ok


def item(code, semester, slot):
    return {"code": code, "semester": semester, "slot": slot}


@pytest.fixture
def good():
    """The hand-built valid S01 plan (CPI 7.42, no overload)."""
    return [
        item("ME2204", 4, "core"), item("CS2207", 4, "IDE-I"),
        item("MA1101", 4, "self-study"), item("MA1201", 4, "self-study"),
        item("ME3101", 5, "core"), item("ME3105", 5, "core"), item("CS3106", 5, "IDE-II"),
        item("CS4113", 7, "IDE-III"),
    ]


def swap(plan, old_code, new_item):
    return [new_item if i["code"] == old_code else i for i in plan]


def fails(plan, student, kb, cpi=7.42):
    return failed_ids(check_plan(plan, student, kb, cpi))


def test_good_plan_passes_everything(good, student, kb):
    results = check_plan(good, student, kb, 7.42)
    assert hard_ok(results)
    assert failed_ids(results, "soft") == []


def test_fake_course_code(good, student, kb):
    assert fails(good + [item("CS9999", 5, "overload")], student, kb) == ["KB_UNKNOWN"]


def test_me3101_without_me2204(good, student, kb):
    plan = [i for i in good if i["code"] != "ME2204"]
    assert "R1_PREREQ" in fails(plan, student, kb)


def test_me3101_with_me2204_in_same_semester(good, student, kb):
    plan = swap(good, "ME2204", item("ME2204", 5, "core"))
    assert "R1_PREREQ" in fails(plan, student, kb)


def test_ide_in_semester_6(good, student, kb):
    assert "R2_IDE_SLOTS" in fails(good + [item("CS3106", 6, "IDE-II")], student, kb)


def test_cs2207_in_ide_ii_slot(good, student, kb):
    assert "R2_IDE_SLOTS" in fails(swap(good, "CS3106", item("CS2207", 5, "IDE-II")), student, kb)


def test_missing_ide(good, student, kb):
    assert fails([i for i in good if i["code"] != "CS4113"], student, kb) == ["R2_IDE_SLOTS"]


def test_mechanical_ide_for_mechanical_student(good, student, kb):
    # No Mechanical IDE is in the KB, so put a Mechanical course (ME3101) in an IDE slot.
    plan = swap(good, "CS3106", item("ME3101", 5, "IDE-II"))
    plan = [i for i in plan if not (i["code"] == "ME3101" and i["slot"] == "core")]
    assert "R3_IDE_ELIGIBILITY" in fails(plan, student, kb)


def test_overload_with_cpi_7_42(good, student, kb):
    assert fails(good + [item("CS3103", 5, "overload")], student, kb) == ["R4_OVERLOAD"]


def test_overload_in_semester_4(good, student, kb):
    assert "R4_OVERLOAD" in fails(good + [item("CS3103", 4, "overload")], student, kb, cpi=8.1)


def test_two_overloads_in_one_semester(good, student, kb):
    plan = good + [item("CS3103", 5, "overload"), item("CS2103", 5, "overload")]
    assert fails(plan, student, kb, cpi=8.1) == ["R4_OVERLOAD"]


def test_minor_course_hidden_in_core_slot_is_still_overload(good, student, kb):
    assert "R4_OVERLOAD" in fails(good + [item("CS3103", 5, "core")], student, kb)


def test_one_overload_with_cpi_8_1_passes_but_warns_r6(good, student, kb):
    results = check_plan(good + [item("CS3103", 5, "overload")], student, kb, 8.1)
    assert hard_ok(results)
    assert failed_ids(results, "soft") == ["R6_COURSE_COUNT"]


def test_semester_5_course_with_first_year_f(good, student, kb):
    next(c for c in student["completed_courses"] if c["code"] == "MA1101")["grade"] = "F"
    assert "R5_FIRST_YEAR_CLEARED" in fails(good, student, kb)


def test_completed_course(good, student, kb):
    assert "KB_COMPLETED" in fails(good + [item("CS1201", 5, "overload")], student, kb, cpi=8.1)


def test_unavailable_course(good, student, kb):
    assert "KB_UNAVAILABLE" in fails(good + [item("MA2203", 4, "core")], student, kb)


def test_course_not_offered_that_semester(good, student, kb):
    assert "KB_NOT_OFFERED" in fails(good + [item("CS3103", 6, "overload")], student, kb, cpi=8.1)


def test_live_param_change_unlocks_overload(good, student, kb):
    kb["rules"]["R4_OVERLOAD"]["params"]["min_cpi"] = 7.0
    assert fails(good + [item("CS3103", 5, "overload")], student, kb) == []


def test_live_kind_change_makes_r6_hard(good, student, kb):
    kb["rules"]["R6_COURSE_COUNT"]["kind"] = "hard"
    assert fails(good + [item("CS3103", 5, "overload")], student, kb, cpi=8.1) == ["R6_COURSE_COUNT"]


def test_same_course_twice(good, student, kb):
    plan = good + [item("CS3103", 5, "overload"), item("CS3103", 7, "overload")]
    assert "KB_DUPLICATE" in fails(plan, student, kb, cpi=8.1)


def test_core_course_dropped(good, student, kb):
    assert fails([i for i in good if i["code"] != "ME3105"], student, kb) == ["KB_CORE_MISSING"]


def test_all_core_dropped(good, student, kb):
    plan = [i for i in good if i["slot"] != "core"]
    results = check_plan(plan, student, kb, 7.42)
    missing = next(r for r in results if r["id"] == "KB_CORE_MISSING")["problems"]
    assert len(missing) == 3 and not hard_ok(results)


def test_self_study_of_unavailable_or_not_passed_course(good, student, kb):
    assert "KB_SELF_STUDY" in fails(good + [item("MA2203", 4, "self-study")], student, kb)
    assert "KB_SELF_STUDY" in fails(good + [item("CS2103", 4, "self-study")], student, kb)


def test_online_item_without_internship_is_a_hard_fail(good, student, kb):
    assert fails(good + [item("CS2103", 7, "online")], student, kb) == ["R7_NPTEL_INTERNSHIP"]


def test_online_item_with_internship_passes(good, student, kb):
    student["semester_long_internship"] = True
    assert fails(good + [item("CS2103", 7, "online")], student, kb) == []


def test_no_online_items_keeps_r7_info(good, student, kb):
    r7 = next(r for r in check_plan(good, student, kb, 7.42) if r["id"] == "R7_NPTEL_INTERNSHIP")
    assert (r7["ok"], r7["kind"]) == (True, "info")
