"""The planner: a pure, deterministic function. No LLM, no randomness.

Same student + KB + policy + CPI  ->  same plan, item for item.
Every loop runs over sorted codes or semesters, and ties break by course code.
The plan then goes through the rule checker before anyone sees it.
"""
import hashlib
import json
import re

from buddy.cpi import unlock_table
from buddy.profile import diagnose, grade_point
from buddy.rules import check_plan, params, passed_codes

CODE_RE = re.compile(r"\b[A-Z]{2}\d{4}\b")
SLOT_ORDER = {"core": 0, "IDE-I": 1, "IDE-II": 1, "IDE-III": 1, "overload": 2, "self-study": 3}


# --- small helpers -------------------------------------------------------------

def matching_topics(course, skill, kb):
    """The course's syllabus topics that match the policy keywords for this skill."""
    words = kb["policy"]["skill_keywords"][skill]
    return [topic for topic in course["skills"] if any(w in topic.lower() for w in words)]


def covers(course, skill, kb):
    return bool(matching_topics(course, skill, kb))


def overlaps(code, kb):
    """Overlaps are two-way, whichever course lists them in the data."""
    own = {o["course"] for o in kb["courses"][code]["overlaps_with"]}
    back = {c for c, x in kb["courses"].items() if code in {o["course"] for o in x["overlaps_with"]}}
    return own | back


def citations(course):
    return [f"{s['src']} p.{s['pdf_page']}" for s in course["source"]]


def new_item(code, semester, slot, kb, reasons):
    c = kb["courses"][code]
    return {"code": code, "title": c["title"], "semester": semester, "slot": slot,
            "credits": 0.0 if slot == "self-study" else c["credits"],
            "reasons": reasons, "sources": citations(c)}


def skill_reasons(course, diag, kb):
    """CLOSES_GAP needs enough matching topics (policy gap_match); one weak match only HELPS_WITH_GAP."""
    need = kb["policy"]["gap_match"]["closes_min_topics"]
    reasons = []
    for s in diag["gaps"]:
        n = len(matching_topics(course, s, kb))
        if n >= need:
            reasons.append(f"CLOSES_GAP:{s}")
        elif n > 0:
            reasons.append(f"HELPS_WITH_GAP:{s}")
    reasons += [f"GOAL:{s}" for s in diag["goal_needs"] if s not in diag["gaps"] and covers(course, s, kb)]
    return reasons


def practical_hours(course):
    """P in 'L-T-P' (e.g. '3-0-2' -> 2.0)."""
    return float(course["ltp"].split("-")[2])


def hands_on_match(course, diag):
    return "hands_on" in diag.get("preference_tags", []) and practical_hours(course) > 0


def score(course, diag, kb, fixed):
    w = kb["policy"]["selection_weights"]
    kinds = [r.split(":")[0] for r in skill_reasons(course, diag, kb)]
    clash = len(overlaps(course["code"], kb) & fixed)
    return (w["closes_gap"] * kinds.count("CLOSES_GAP") + w["helps_with_gap"] * kinds.count("HELPS_WITH_GAP")
            + w["goal_skill"] * kinds.count("GOAL") + w["overlap"] * clash
            + w["hands_on"] * hands_on_match(course, diag))


def requests_from(student, kb):
    """Course requests stored in memory. 'next semester' = first planned semester."""
    requests = []
    for f in student["facts"]:
        if f["kind"] != "request":
            continue
        sem = student["planning_for_semesters"][0] if "next semester" in f["value"].lower() else None
        for code in CODE_RE.findall(f["value"]):
            requests.append({"code": code, "semester": sem})
    return requests


# --- the planner ---------------------------------------------------------------

def make_plan(student, diag, kb, cpi, requests):
    courses = kb["courses"]
    planning = student["planning_for_semesters"]
    done = passed_codes(student, kb)
    r4 = params(kb, "R4_OVERLOAD")
    items, skips, not_possible, warnings = [], [], [], []
    unlock = []
    if cpi < r4["min_cpi"]:
        unlock = unlock_table(cpi, student["cpi"]["credits_completed"], kb, planning)

    # 0. Already known: never planned again.
    for c in sorted(student["completed_courses"], key=lambda c: c["code"]):
        if c["code"] in done:
            skips.append({"code": c["code"], "title": courses[c["code"]]["title"],
                          "reasons": [f"COMPLETED:{c['grade']}"]})

    # 1. Core courses are fixed by the curriculum.
    for code in sorted(courses):
        c = courses[code]
        if c["category"] == "me_core" and c["slot"].get("semester") in planning and code not in done:
            unlocks = [f"UNLOCKS:{o}" for o in sorted(courses) if code in courses[o]["official_prerequisites"]]
            items.append(new_item(code, c["slot"]["semester"], "core", kb,
                                  ["CORE"] + unlocks + skill_reasons(c, diag, kb)))
    fixed = done | {i["code"] for i in items}

    # 2. One IDE per IDE slot: best score wins, ties by code.
    ide_slots = params(kb, "R2_IDE_SLOTS")["ide_slots_by_semester"]
    for sem in sorted(int(s) for s in ide_slots):
        slot = ide_slots[str(sem)]
        if sem not in planning:
            continue
        cands = [courses[c] for c in sorted(courses)
                 if courses[c]["slot"].get("ide") == slot and courses[c]["available_to_me"]
                 and c not in done and sem in courses[c]["offered_in"]["semesters"]
                 and courses[c]["dept"] != student["department"]]
        if not cands:
            warnings.append(f"No {slot} course in the knowledge base for Semester {sem}")
            continue
        ranked = sorted(cands, key=lambda c: (-score(c, diag, kb, fixed), c["code"]))
        best = ranked[0]
        reasons = skill_reasons(best, diag, kb)
        if len(ranked) == 1:
            reasons.append(f"ONLY_OPTION:{slot}")
        for other in ranked[1:]:
            clash = sorted(overlaps(other["code"], kb) & fixed)
            if clash:
                reasons.append(f"AVOIDS_OVERLAP:{other['code']}")
            skips.append({"code": other["code"], "title": other["title"],
                          "reasons": [f"REPEATS:{x}" for x in clash] + [f"CHOSEN_INSTEAD:{best['code']}"]})
        reasons += [f"OVERLAPS:{x}" for x in sorted(overlaps(best["code"], kb) & fixed)]
        items.append(new_item(best["code"], sem, slot, kb, reasons))

    # 3. Overload (minor courses): only if R4 allows it. A requested course may
    #    overlap a core course (with a trade-off note); an unrequested one may not.
    requested = {r["code"] for r in requests}
    minor = [c for c in sorted(courses) if courses[c]["category"] == "minor_aids" and c not in done]
    if cpi >= r4["min_cpi"]:
        # 3a. A requested course goes in its best semester: one that needs no DAPC approval (R6) and does not
        #     sit beside the core course it overlaps; earliest wins ties. Earlier options are mentioned.
        for code in sorted(requested & set(minor)):
            c = courses[code]
            sems = [s for s in c["offered_in"]["semesters"] if s in planning and s >= r4["min_semester"]]
            if not c["available_to_me"] or not sems:
                continue
            best = min(sems, key=lambda s: (needs_approval(s, kb), beside_overlap(code, s, items, kb), s))
            reasons = ["REQUESTED"] + skill_reasons(c, diag, kb)
            reasons += [f"OVERLAPS:{x}" for x in sorted(overlaps(code, kb) & fixed)]
            for s in sems:
                if s < best and needs_approval(s, kb):
                    reasons.append(f"EARLIER_WITH_APPROVAL:{s}")
                if s < best and beside_overlap(code, s, items, kb):
                    reasons.append(f"EARLIER_BESIDE_OVERLAP:{s}")
                if s > best:
                    reasons.append(f"ALSO_OFFERED:{s}")
            items.append(new_item(code, best, "overload", kb, reasons))
        # 3b. Fill the other overload places with unrequested courses that don't repeat anything.
        for sem in planning:
            if sem < r4["min_semester"]:
                continue
            used = sum(1 for i in items if i["semester"] == sem and i["slot"] == "overload")
            taken = {i["code"] for i in items}
            cands = [courses[c] for c in minor
                     if c not in taken and courses[c]["available_to_me"]
                     and sem in courses[c]["offered_in"]["semesters"]
                     and (c in requested or not overlaps(c, kb) & fixed)]
            ranked = sorted(cands, key=lambda c: (c["code"] not in requested, -score(c, diag, kb, fixed), c["code"]))
            for c in ranked[:r4["max_extra_courses_per_semester"] - used]:
                reasons = (["REQUESTED"] if c["code"] in requested else []) + skill_reasons(c, diag, kb)
                reasons += [f"OVERLAPS:{x}" for x in sorted(overlaps(c["code"], kb) & fixed)]
                reasons += [f"ALSO_OFFERED:{s}" for s in c["offered_in"]["semesters"]
                            if s != sem and s in planning and s >= r4["min_semester"]]
                items.append(new_item(c["code"], sem, "overload", kb, reasons))
        planned = {i["code"] for i in items}
        for code in minor:
            if code not in planned:
                clash = sorted(overlaps(code, kb) & fixed)
                skips.append({"code": code, "title": courses[code]["title"],
                              "reasons": [f"REPEATS:{x}" for x in clash] or ["NO_FREE_OVERLOAD_SEMESTER"]})
    else:
        for code in minor:
            not_possible.append({"code": code, "title": courses[code]["title"], "reasons": ["R4_OVERLOAD"],
                                 "problems": [f"overload (an extra course such as an AI&DS minor course) needs "
                                              f"CPI >= {r4['min_cpi']}; CPI is {cpi}"],
                                 "alternatives": spi_paths(courses[code], unlock, kb)})

    # 4. Recommended background: soft warnings only, quoting the syllabus evidence.
    for it in items:
        earlier = done | {i["code"] for i in items if i["semester"] < it["semester"]}
        for bg in courses[it["code"]]["recommended_background"]:
            status = background_status(bg["course"], earlier, student, kb)
            if status:
                it["reasons"].append(f"{status}:{bg['course']}")
                warnings.append(f"{it['code']}: {bg['course']} background is "
                                f"{'weak' if status == 'WEAK_BACKGROUND' else 'missing'} ({bg['evidence']})")

    # 5. Self-study for each gap, using the syllabus of the graded course that showed it.
    hours = diag["self_study_hours"]
    for gap in diag["gaps"]:
        skill = next(s for s in diag["skills"] if s["skill"] == gap)
        codes = [code for e in skill["evidence"] if e["source"] == "graded"
                 for code in CODE_RE.findall(e["value"]) if code in courses]
        if not codes:
            warnings.append(f"No course syllabus to revise {gap} from")
            continue
        reasons = [f"REVISES:{gap}"]
        if hours:
            reasons.append(f"HOURS:{hours // len(diag['gaps'])}")
        if skill["status"] == "conflict":
            reasons.append(f"CONFLICT:{gap}")
        study = new_item(codes[0], planning[0], "self-study", kb, reasons)
        study["topics"] = matching_topics(courses[codes[0]], gap, kb)    # exactly what to revise
        items.append(study)
        for s in skips:     # the passed course is not re-registered; its revision is self-study
            if s["code"] == codes[0]:
                s["reasons"] = ["REVISED_IN_SELF_STUDY"]

    # 6. Unavailable courses: mention only if they would have helped.
    for code in sorted(courses):
        c = courses[code]
        helps = [s for s in diag["gaps"] + diag["goal_needs"] if covers(c, s, kb)]
        if not c["available_to_me"] and helps:
            not_possible.append({"code": code, "title": c["title"],
                                 "reasons": ["KB_UNAVAILABLE"] + [f"WOULD_HELP:{s}" for s in dict.fromkeys(helps)],
                                 "problems": [f"{code} is not open to {student['department']} students"],
                                 "alternatives": []})

    for it in items:          # the stored hands-on preference, visible in the reasons
        if it["slot"] != "self-study" and hands_on_match(courses[it["code"]], diag):
            it["reasons"].append(f"HANDS_ON:{practical_hours(courses[it['code']]):g}")
    items.sort(key=lambda i: (i["semester"], SLOT_ORDER[i["slot"]], i["code"]))
    request_entries = check_requests(requests, items, student, kb, cpi, unlock)
    asked = {e["code"] for e in request_entries}
    not_possible = request_entries + [e for e in not_possible if e["code"] not in asked]
    sem_credits = kb["reference"]["mechanical_semester_credits"]
    credits = {str(s): sem_credits[str(s)]["total"] + sum(i["credits"] for i in items
                                                     if i["semester"] == s and i["slot"] == "overload")
               for s in planning}
    return {"student_id": student["id"], "cpi": cpi, "items": items, "skips": skips,
            "not_possible": not_possible, "warnings": warnings, "unlock": unlock,
            "credits": credits, "requests": requests}


def background_status(code, earlier, student, kb):
    """None if the background is fine, else WEAK_BACKGROUND or MISSING_BACKGROUND."""
    grades = {c["code"]: c["grade"] for c in student["completed_courses"]}
    weak_max = kb["policy"]["skill_levels"]["graded"]["gap_max_grade_point"]
    if code in grades and grade_point(grades[code], kb) <= weak_max:
        return "WEAK_BACKGROUND"
    if code in earlier or overlaps(code, kb) & earlier:
        return None
    return "MISSING_BACKGROUND"


def needs_approval(sem, kb):
    """Would one overload course in this semester go over the R6 lecture-course limit?"""
    base = kb["reference"]["mechanical_lecture_course_counts"][str(sem)]
    return base + 1 > kb["rules"]["R6_COURSE_COUNT"]["params"]["max_lecture_courses"]


def beside_overlap(code, sem, items, kb):
    """Is a core course that this course overlaps in the same semester?"""
    return bool(overlaps(code, kb) & {i["code"] for i in items if i["semester"] == sem and i["slot"] == "core"})


def spi_paths(course, unlock, kb):
    """Semesters where this course runs and the CPI path would unlock overload; lowest SPI first.
    A semester where it would need DAPC approval (R6) is marked IF_SPI_APPROVAL."""
    rows = sorted((r for r in unlock if r["possible"] and r["unlocks_overload_in"] in course["offered_in"]["semesters"]),
                  key=lambda r: r["spi_needed"])
    return [f"{'IF_SPI_APPROVAL' if needs_approval(r['unlocks_overload_in'], kb) else 'IF_SPI'}:"
            f"{r['spi_needed']}:{r['unlocks_overload_in']}" for r in rows]


def check_requests(requests, items, student, kb, cpi, unlock):
    """Try each requested course in the requested semester; report what blocks it."""
    out = []
    for req in requests:
        code, sem = req["code"], req["semester"]
        planned = [i for i in items if i["code"] == code]
        if planned and (sem is None or planned[0]["semester"] == sem):
            continue
        entry = {"code": code, "semester": sem, "requested": True, "reasons": [], "problems": [], "alternatives": []}
        course = kb["courses"].get(code)
        if course is None or sem is None:
            entry["reasons"] = ["KB_UNKNOWN"] if course is None else []
            entry["problems"] = [f"{code} is not a course in the knowledge base"] if course is None else []
            if course is not None and planned:
                entry["alternatives"] = [f"PLANNED_IN:{planned[0]['semester']}"]
            if entry["problems"] or entry["alternatives"]:
                out.append(entry)
            continue
        entry["title"] = course["title"]
        slot = "core" if course["category"] == "me_core" else course["slot"].get("ide", "overload")
        trial = [i for i in items if i["code"] != code]
        if slot.startswith("IDE"):      # an IDE request replaces the IDE already in that slot
            trial = [i for i in trial if not (i["slot"] == slot and i["semester"] == sem)]
        trial.append({"code": code, "semester": sem, "slot": slot})
        for r in check_plan(trial, student, kb, cpi):
            mine = [p for p in r["problems"] if code in p]
            if mine and r["kind"] == "hard":
                entry["reasons"].append(r["id"])
                entry["problems"] += mine
        if not entry["reasons"]:
            continue
        if planned:
            entry["alternatives"].append(f"PLANNED_IN:{planned[0]['semester']}")
        core_now = {i["code"] for i in items if i["slot"] == "core"}
        entry["alternatives"] += [f"COVERED_BY:{x}" for x in sorted(overlaps(code, kb) & core_now)]
        entry["alternatives"] += spi_paths(course, unlock, kb)
        out.append(entry)
    return out


def input_hash(student, kb, cpi):
    data = {"student": student, "cpi": cpi,
            "kb": {k: kb[k] for k in ("courses", "rules", "reference", "policy")}}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def plan_for(student, kb, cpi=None, requests=None):
    """Diagnose, plan, then check. cpi=None uses the stored CPI; a number is a what-if.

    requests=None uses the requests stored in memory; chat passes its own to test one.
    """
    cpi = student["cpi"]["value"] if cpi is None else cpi
    diag = diagnose(student, kb)
    plan = make_plan(student, diag, kb, cpi, requests_from(student, kb) if requests is None else requests)
    plan["diagnosis"] = diag
    plan["what_if"] = cpi != student["cpi"]["value"]
    plan["checks"] = check_plan(plan["items"], student, kb, cpi)
    plan["input_hash"] = input_hash(student, kb, cpi)
    return plan
