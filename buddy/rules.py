"""The plan checker. One small function per rule; numbers come from rules.json params.

A plan item is a dict: {code, semester, slot, ...}. Slots:
core | IDE-I | IDE-II | IDE-III | overload | self-study | online (NPTEL, R7).
Self-study items revise topics of a course already done: no credit, so only
KB_UNKNOWN applies to them.

Each check returns a list of problem strings (empty = rule passed).
"""

SLOTS = ["core", "IDE-I", "IDE-II", "IDE-III", "overload", "self-study", "online"]


def and_list(values):
    """[5, 7] -> '5 and 7'; [3, 5, 7] -> '3, 5 and 7'."""
    values = [str(v) for v in values]
    return values[0] if len(values) == 1 else ", ".join(values[:-1]) + " and " + values[-1]


def params(kb, rule_id):
    return kb["rules"][rule_id]["params"]


def for_credit(items):
    return [i for i in items if i["slot"] != "self-study"]


def passed_codes(student, kb):
    failing = params(kb, "R1_PREREQ")["failing_grades"]
    return {c["code"] for c in student["completed_courses"] if c["grade"] not in failing}


def is_overload(item, kb):
    """Overload = beyond the department list. A non-ME course put in a 'core' slot counts too."""
    course = kb["courses"][item["code"]]
    return item["slot"] == "overload" or (item["slot"] == "core" and course["category"] != "me_core")


# --- KB checks (from courses.json and the profile) ---------------------------

def check_kb_unknown(items, student, kb, cpi):
    problems = [f"{i['code']} is not a course in the knowledge base" for i in items if i["code"] not in kb["courses"]]
    problems += [f"{i['code']}: unknown slot {i['slot']!r}" for i in items if i["slot"] not in SLOTS]
    return problems


def check_kb_completed(items, student, kb, cpi):
    done = passed_codes(student, kb)
    return [f"{i['code']} is already completed; it cannot be taken again"
            for i in for_credit(items) if i["code"] in done]


def check_kb_unavailable(items, student, kb, cpi):
    return [f"{i['code']} is not open to {student['department']} students"
            for i in for_credit(items) if not kb["courses"][i["code"]]["available_to_me"]]


def check_kb_not_offered(items, student, kb, cpi):
    problems = []
    for i in for_credit(items):
        offered = kb["courses"][i["code"]]["offered_in"]["semesters"]
        if i["semester"] not in offered:
            problems.append(f"{i['code']} is not offered in Semester {i['semester']} "
                            f"(runs in Semester{'s' if len(offered) > 1 else ''} {and_list(offered)})")
    return problems


def check_kb_duplicate(items, student, kb, cpi):
    codes = [i["code"] for i in for_credit(items)]
    return [f"{c} is planned {codes.count(c)} times" for c in sorted(set(codes)) if codes.count(c) > 1]


def check_kb_core_missing(items, student, kb, cpi):
    """Every compulsory Mechanical core course (category me_core) must be in its own semester."""
    done = passed_codes(student, kb)
    problems = []
    for code, c in sorted(kb["courses"].items()):
        sem = c["slot"].get("semester")
        if c["category"] == "me_core" and sem in student["planning_for_semesters"] and code not in done:
            if not any(i["code"] == code and i["slot"] == "core" and i["semester"] == sem for i in items):
                problems.append(f"{code} {c['title']} is compulsory core in Semester {sem} but is not in the plan")
    return problems


def check_kb_self_study(items, student, kb, cpi):
    """Self-study revises a course already passed, so it must be passed and open to the student."""
    done = passed_codes(student, kb)
    problems = []
    for i in items:
        if i["slot"] != "self-study":
            continue
        if not kb["courses"][i["code"]]["available_to_me"]:
            problems.append(f"self-study of {i['code']}: the course is not open to {student['department']} students")
        elif i["code"] not in done:
            problems.append(f"self-study of {i['code']}: only a course you have passed can be revised")
    return problems


# --- Institute rules R1-R7 ---------------------------------------------------

def check_r1_prereq(items, student, kb, cpi):
    done = passed_codes(student, kb)
    problems = []
    for i in for_credit(items):
        for pre in kb["courses"][i["code"]]["official_prerequisites"]:
            earlier = any(j["code"] == pre and j["semester"] < i["semester"] for j in for_credit(items))
            if pre not in done and not earlier:
                problems.append(f"{i['code']} in Semester {i['semester']} needs {pre} passed in an earlier semester")
    return problems


def check_r2_ide_slots(items, student, kb, cpi):
    slot_of_sem = {int(s): name for s, name in params(kb, "R2_IDE_SLOTS")["ide_slots_by_semester"].items()}
    problems = []
    for i in for_credit(items):
        if not i["slot"].startswith("IDE"):
            continue
        if slot_of_sem.get(i["semester"]) != i["slot"]:
            problems.append(f"Semester {i['semester']} has no {i['slot']} slot")
        own = kb["courses"][i["code"]]["slot"].get("ide")
        if own != i["slot"]:
            problems.append(f"{i['code']} cannot fill {i['slot']} (it is {own or 'not an IDE'})")
    for sem, name in sorted(slot_of_sem.items()):
        if sem in student["planning_for_semesters"]:
            n = sum(1 for i in items if i["semester"] == sem and i["slot"] == name)
            if n != 1:
                problems.append(f"Semester {sem} needs exactly one {name}, plan has {n}")
    return problems


def check_r3_ide_eligibility(items, student, kb, cpi):
    dept = params(kb, "R3_IDE_ELIGIBILITY")["student_dept"]
    return [f"{i['code']} is a {dept} course, so it cannot be an IDE for a {dept} student"
            for i in for_credit(items)
            if i["slot"].startswith("IDE") and kb["courses"][i["code"]]["dept"] == dept]


def check_r4_overload(items, student, kb, cpi):
    p = params(kb, "R4_OVERLOAD")
    problems, per_sem = [], {}
    for i in for_credit(items):
        if not is_overload(i, kb):
            continue
        per_sem[i["semester"]] = per_sem.get(i["semester"], 0) + 1
        if i["semester"] < p["min_semester"]:
            problems.append(f"{i['code']}: overload is only allowed from Semester {p['min_semester']}")
        if cpi < p["min_cpi"]:
            problems.append(f"{i['code']}: overload needs CPI >= {p['min_cpi']}, CPI is {cpi}")
    for sem, n in sorted(per_sem.items()):
        if n > p["max_extra_courses_per_semester"]:
            problems.append(f"Semester {sem} has {n} overload courses, max is {p['max_extra_courses_per_semester']}")
    return problems


def check_r5_first_year(items, student, kb, cpi):
    p = params(kb, "R5_FIRST_YEAR_CLEARED")
    failing = params(kb, "R1_PREREQ")["failing_grades"]
    failed = [c["code"] for c in student["completed_courses"]
              if c["semester"] in p["first_year_semesters"] and c["grade"] in failing]
    if student["all_first_year_passed"] and not failed:
        return []
    return [f"{i['code']} is a third-year course, but first-year courses are not all passed {failed}"
            for i in for_credit(items) if i["semester"] in p["third_year_semesters"]]


def check_r6_course_count(items, student, kb, cpi):
    p = params(kb, "R6_COURSE_COUNT")
    base = kb["reference"]["mechanical_lecture_course_counts"]
    problems = []
    for sem in student["planning_for_semesters"]:
        extra = [i for i in for_credit(items) if i["semester"] == sem and is_overload(i, kb)
                 and int(kb["courses"][i["code"]]["ltp"].split("-")[0]) > 0]
        n = base[str(sem)] + len(extra)
        if n > p["max_with_approval"]:
            problems.append(f"Semester {sem}: {n} lecture courses, above {p['max_with_approval']} even with approval")
        elif n > p["max_lecture_courses"]:
            problems.append(f"Semester {sem}: {n} lecture courses; more than {p['max_lecture_courses']} "
                            f"needs Faculty Advisor recommendation and DAPC approval")
    return problems


def check_r7_nptel(items, student, kb, cpi):
    """Online (NPTEL/SWAYAM) credit only in the internship semester, with the internship flag, up to max_courses."""
    p = params(kb, "R7_NPTEL_INTERNSHIP")
    online = [i for i in items if i["slot"] == "online"]
    problems = []
    for i in online:
        if i["semester"] != p["semester"]:
            problems.append(f"{i['code']}: online courses count only in Semester {p['semester']}")
        elif not student.get(p["requires"], False):
            problems.append(f"{i['code']}: online courses count only with an approved Semester {p['semester']} "
                            f"internship ({p['requires']} is not set)")
    if len(online) > p["max_courses"]:
        problems.append(f"{len(online)} online courses; at most {p['max_courses']} count")
    return problems


CHECKS = [
    ("KB_UNKNOWN", "hard", check_kb_unknown),
    ("KB_COMPLETED", "hard", check_kb_completed),
    ("KB_UNAVAILABLE", "hard", check_kb_unavailable),
    ("KB_NOT_OFFERED", "hard", check_kb_not_offered),
    ("KB_DUPLICATE", "hard", check_kb_duplicate),
    ("KB_CORE_MISSING", "hard", check_kb_core_missing),
    ("KB_SELF_STUDY", "hard", check_kb_self_study),
    ("R1_PREREQ", None, check_r1_prereq),
    ("R2_IDE_SLOTS", None, check_r2_ide_slots),
    ("R3_IDE_ELIGIBILITY", None, check_r3_ide_eligibility),
    ("R4_OVERLOAD", None, check_r4_overload),
    ("R5_FIRST_YEAR_CLEARED", None, check_r5_first_year),
    ("R6_COURSE_COUNT", None, check_r6_course_count),
    ("R7_NPTEL_INTERNSHIP", None, check_r7_nptel),
]


# R7 is 'info' in rules.json: it only applies when the plan has online items. If it applies and is
# broken, the online credit is not valid, so the plan is invalid.
HARD_WHEN_BROKEN = {"R7_NPTEL_INTERNSHIP"}


def check_plan(items, student, kb, cpi):
    """Run every check. kind None = take hard/soft/info from rules.json.

    Items with unknown codes fail KB_UNKNOWN and are left out of the other
    checks (those need the course record).
    """
    known = [i for i in items if i["code"] in kb["courses"] and i["slot"] in SLOTS]
    results = []
    for rule_id, kind, fn in CHECKS:
        kind = kind or kb["rules"][rule_id]["kind"]
        problems = fn(items if rule_id == "KB_UNKNOWN" else known, student, kb, cpi)
        if problems and rule_id in HARD_WHEN_BROKEN:
            kind = "hard"
        results.append({"id": rule_id, "kind": kind, "ok": not problems, "problems": problems})
    return results


def failed_ids(results, kind="hard"):
    return [r["id"] for r in results if not r["ok"] and r["kind"] == kind]


def hard_ok(results):
    return not failed_ids(results, "hard")
