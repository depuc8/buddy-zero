"""Load and validate the knowledge base (institute data) and the buddy policy.

Institute data: courses.json, rules.json, sources.json, student_profile.json (seed).
Buddy policy:   policy.json (our own thresholds and keyword map).
Keys starting with "_" are notes for humans: they are dropped on load, so the
code never reads them and they never reach the LLM.
"""
import json
import re
from contextlib import contextmanager
from pathlib import Path

from buddy.rules import CHECKS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FILES = ["courses", "rules", "sources", "student_profile", "policy"]
# Rules the checker implements (rules.py CHECKS entries that read their kind from rules.json).
RULE_IDS = [rule_id for rule_id, kind, _ in CHECKS if kind is None]
CODE_PATTERN = re.compile(r"^[A-Z]{2}\d{4}$")


class KBError(Exception):
    """Raised when the data files are broken. The buddy refuses to start."""


def strip_notes(value):
    """Recursively drop every key that starts with '_'."""
    if isinstance(value, dict):
        return {k: strip_notes(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [strip_notes(v) for v in value]
    return value


def load_kb(data_dir=DATA_DIR):
    """Read all files, validate them, and return one dict.

    Result keys: courses (by code), rules (by id), reference, sources, profile,
    policy, warnings (list of non-fatal data notes).
    """
    raw = {}
    for name in FILES:
        path = Path(data_dir) / f"{name}.json"
        try:
            raw[name] = strip_notes(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError) as e:
            raise KBError(f"cannot read {path.name}: {e}")

    errors, warnings = [], []
    kb = {"profile": raw["student_profile"], "policy": raw["policy"]}
    with field_errors("courses.json"):
        kb["courses"] = {c["code"]: c for c in raw["courses"]["courses"]}
    with field_errors("rules.json"):
        kb["rules"] = {r["id"]: r for r in raw["rules"]["rules"]}
        kb["reference"] = raw["rules"]["reference_data"]
    with field_errors("sources.json"):
        kb["sources"] = raw["sources"]["sources"]
    if len(kb["courses"]) != len(raw["courses"]["courses"]):
        errors.append("courses.json: duplicate course codes")
    with field_errors("courses.json"):
        check_courses(kb, errors, warnings)
    with field_errors("rules.json"):
        check_rules(kb, errors, warnings)
    with field_errors("student_profile.json"):
        check_profile(kb, errors)
    with field_errors("policy.json"):
        check_policy(kb, errors)
    if errors:
        raise KBError("data validation failed:\n  - " + "\n  - ".join(errors))
    kb["warnings"] = warnings
    return kb


@contextmanager
def field_errors(filename):
    """Turn a missing field or a wrong type deep inside a file into a readable KBError."""
    try:
        yield
    except KeyError as e:
        raise KBError(f"{filename}: missing field {e}")
    except (TypeError, ValueError, AttributeError) as e:
        raise KBError(f"{filename}: a field has the wrong type ({e})")


def check_sources(where, source_list, kb, errors):
    """Every course and rule must cite at least one known source with a PDF page."""
    if not isinstance(source_list, list) or not source_list:
        errors.append(f"{where}: needs at least one source")
        return
    for s in source_list:
        if s.get("src") not in kb["sources"]:
            errors.append(f"{where}: unknown source key {s.get('src')!r}")
    if not any(isinstance(s.get("pdf_page"), int) for s in source_list):
        errors.append(f"{where}: no source gives a pdf_page")


def check_courses(kb, errors, warnings):
    courses = kb["courses"]
    required = ["title", "credits", "ltp", "dept", "category", "offered_in",
                "available_to_me", "official_prerequisites", "recommended_background",
                "overlaps_with", "skills", "source"]
    for code, c in courses.items():
        missing = [f for f in required if f not in c]
        if missing:
            errors.append(f"{code}: missing fields {missing}")
            continue
        if not CODE_PATTERN.match(code):
            errors.append(f"{code}: bad course code format")
        if not isinstance(c["credits"], (int, float)) or c["credits"] <= 0:
            errors.append(f"{code}: credits must be a number > 0")
        if not isinstance(c["offered_in"], dict) or not isinstance(c["offered_in"].get("semesters"), list):
            errors.append(f"{code}: offered_in.semesters must be a list")
        elif not all(isinstance(s, int) and 1 <= s <= 8 for s in c["offered_in"]["semesters"]):
            errors.append(f"{code}: offered_in.semesters must be 1-8")
        for p in c["official_prerequisites"]:
            if p not in courses:
                errors.append(f"{code}: prerequisite {p} is not in the KB")
        for b in c["recommended_background"]:
            if b["course"] not in courses:
                errors.append(f"{code}: recommended background {b['course']} is not in the KB")
        for o in c["overlaps_with"]:
            other = courses.get(o["course"])
            if other is None:
                errors.append(f"{code}: overlap {o['course']} is not in the KB")
            elif code not in [x["course"] for x in other.get("overlaps_with", [])]:
                warnings.append(f"overlap {code} -> {o['course']} is one-way in the data; "
                                f"code treats overlaps as two-way")
        check_sources(code, c["source"], kb, errors)


def check_rules(kb, errors, warnings):
    for rid in sorted(set(kb["rules"]) - set(RULE_IDS)):
        warnings.append(f"rules.json has rule {rid}, but no check implements it, so it is NOT enforced "
                        f"(add a function to rules.py and register it in CHECKS)")
    for rid in RULE_IDS:
        rule = kb["rules"].get(rid)
        if rule is None:
            errors.append(f"rules.json: missing rule {rid}")
            continue
        if rule.get("kind") not in ("hard", "soft", "info"):
            errors.append(f"{rid}: kind must be hard, soft or info")
        if not isinstance(rule.get("params"), dict):
            errors.append(f"{rid}: params must be an object")
        check_sources(rid, rule.get("source", []), kb, errors)

    ref = kb["reference"]
    for sem, cr in ref["mechanical_semester_credits"].items():
        parts = sum(v for k, v in cr.items() if k != "total")
        if abs(parts - cr["total"]) > 1e-9:
            errors.append(f"semester {sem} credits: parts add to {parts}, total says {cr['total']}")


def check_profile(kb, errors):
    p, ref = kb["profile"], kb["reference"]
    trust_policy = p["trust_policy"]
    failing = kb["rules"]["R1_PREREQ"]["params"]["failing_grades"]
    student = p["student"]

    for c in p["completed_courses"]:
        if c["code"] not in kb["courses"]:
            errors.append(f"profile: completed course {c['code']} is not in the KB")
        if c["grade"] not in ref["grade_points"] and c["grade"] not in failing:
            errors.append(f"profile: {c['code']} has unknown grade {c['grade']}")
        if c["source"] not in trust_policy:
            errors.append(f"profile: {c['code']} has unknown source {c['source']}")
    for skill in p["skill_evidence"]:
        for f in skill["facts"]:
            if f["source"] not in trust_policy:
                errors.append(f"profile: skill {skill['skill']!r} has unknown source {f['source']}")
    for sem in student["planning_for_semesters"]:
        if str(sem) not in ref["mechanical_semester_credits"]:
            errors.append(f"profile: no Mechanical credits for planned semester {sem}")
    if student["cpi"]["credits_completed"] <= 0:
        errors.append("profile: credits_completed must be > 0")
    rule_dept = kb["rules"]["R3_IDE_ELIGIBILITY"]["params"]["student_dept"]
    if student["department"] != rule_dept:
        errors.append(f"profile department {student['department']!r} != R3 student_dept {rule_dept!r}")


def check_policy(kb, errors):
    pol, p = kb["policy"], kb["profile"]
    for name, rule in p["trust_policy"].items():
        if isinstance(rule, dict) and rule["trust"] not in pol["trust_rank"]:
            errors.append(f"policy: trust_rank has no entry for {rule['trust']!r} (source {name})")
    for skill in p["skill_evidence"]:
        if skill["skill"] not in pol["skill_keywords"]:
            errors.append(f"policy: no skill_keywords for profile skill {skill['skill']!r}")
    for goal in pol["goal_skills"].values():
        for s in goal["needs"]:
            if s not in pol["skill_keywords"]:
                errors.append(f"policy: goal needs {s!r} but it has no skill_keywords")
    if not isinstance(pol["gap_match"].get("closes_min_topics"), int) or pol["gap_match"]["closes_min_topics"] < 1:
        errors.append("policy: gap_match.closes_min_topics must be a whole number >= 1")
    if not all(isinstance(v, list) for v in pol["preference_keywords"].values()):
        errors.append("policy: preference_keywords must map tags to lists of phrases")
    for w in ("closes_gap", "helps_with_gap", "goal_skill", "overlap", "hands_on"):
        if not isinstance(pol["selection_weights"].get(w), (int, float)):
            errors.append(f"policy: selection_weights.{w} must be a number")
    lv = pol["skill_levels"]
    if lv["graded"]["gap_max_grade_point"] >= lv["graded"]["strength_min_grade_point"]:
        errors.append("policy: graded gap threshold must be below the strength threshold")
    if lv["tested"]["gap_below_percent"] > lv["tested"]["strength_min_percent"]:
        errors.append("policy: tested gap threshold must not be above the strength threshold")


if __name__ == "__main__":
    kb = load_kb()
    print(f"KB OK: {len(kb['courses'])} courses, {len(kb['rules'])} rules, "
          f"{len(kb['sources'])} sources, {len(kb['policy']['skill_keywords'])} policy skills")
    for w in kb["warnings"]:
        print("  note:", w)
