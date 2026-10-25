"""Diagnose the student from memory: skill levels, conflicts, gaps, goal needs.

Pure code. Thresholds and keywords come from data/policy.json, trust from
trust_policy (already stored on every fact by db.py).
"""
import re

CODE_RE = re.compile(r"\b[A-Z]{2}\d{4}\b")
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
HOURS_RE = re.compile(r"(\d+)\s*hours?\s*a\s*week")
LEVEL_RANK = {"gap": 0, "ok": 1, "strength": 2}


def grade_point(grade, kb):
    return kb["reference"]["grade_points"].get(grade, 0)


def fact_level(fact, student, kb):
    """Level one piece of evidence says: gap | ok | strength | claim."""
    levels = kb["policy"]["skill_levels"]
    if fact["source"] == "self_declared":
        return "claim"          # policy: read as a claim of strength, low trust
    if fact["source"] == "graded":
        grades = {c["code"]: c["grade"] for c in student["completed_courses"]}
        points = [grade_point(grades[code], kb) for code in CODE_RE.findall(fact["value"]) if code in grades]
        if not points:
            return None
        p, t = min(points), levels["graded"]
        return "gap" if p <= t["gap_max_grade_point"] else "strength" if p >= t["strength_min_grade_point"] else "ok"
    if fact["source"] == "tested":
        m = PERCENT_RE.search(fact["value"])
        if not m:
            return None
        pct, t = float(m.group(1)), levels["tested"]
        return "gap" if pct < t["gap_below_percent"] else "strength" if pct >= t["strength_min_percent"] else "ok"
    return None


def evidence_text(fact, student, kb):
    """Graded evidence that names completed courses is rebuilt from completed_courses + grade_points,
    so the grade is stored in one place only (no stale hand-written 'grade CD (5/10)')."""
    if fact["source"] != "graded":
        return fact["value"]
    grades = {c["code"]: c["grade"] for c in student["completed_courses"]}
    codes = [c for c in dict.fromkeys(CODE_RE.findall(fact["value"])) if c in grades]
    if not codes:
        return fact["value"]
    best = max(kb["reference"]["grade_points"].values())
    return ", ".join(f"{c} grade {grades[c]} ({grade_point(grades[c], kb):g}/{best:g})" for c in codes)


def resolve_skill(skill, facts, student, kb):
    """Highest-trust real evidence decides. Self-declared alone = unverified."""
    rank = kb["policy"]["trust_rank"]
    evidence = [dict(f, level=fact_level(f, student, kb), value=evidence_text(f, student, kb)) for f in facts]
    real = [e for e in evidence if e["level"] in LEVEL_RANK]
    claims = [e for e in evidence if e["level"] == "claim"]

    if not real:
        return {"skill": skill, "level": "unverified", "decided_by": "self_declared",
                "trust": "low", "status": "unverified", "evidence": evidence, "overruled": []}

    top_trust = max(rank[e["trust"]] for e in real)
    top = [e for e in real if rank[e["trust"]] == top_trust]
    decider = min(top, key=lambda e: LEVEL_RANK[e["level"]])   # same trust, disagree: be cautious
    level = decider["level"]

    disagrees = [e for e in real if e["level"] != level]
    disagrees += [e for e in claims if level != "strength"]
    if disagrees:
        status = "conflict"
    elif claims:
        status = "confirmed"
    else:
        status = "consistent"
    return {"skill": skill, "level": level, "decided_by": decider["source"],
            "trust": decider["trust"], "status": status, "evidence": evidence,
            "overruled": disagrees}


def goal_needs(goal_text, kb):
    needs = []
    for goal in kb["policy"]["goal_skills"].values():
        if any(re.search(rf"\b{re.escape(w)}\b", goal_text, re.IGNORECASE) for w in goal["match"]):
            needs += [s for s in goal["needs"] if s not in needs]
    return needs


def preference_tags(facts, kb):
    """Tags (e.g. 'hands_on') switched on by any stored preference text, via policy preference_keywords."""
    texts = [f["value"].lower() for f in facts if f["kind"] == "preference"]
    return [tag for tag, words in kb["policy"]["preference_keywords"].items()
            if any(w in t for t in texts for w in words)]


def diagnose(student, kb):
    facts = student["facts"]
    skills = []
    for name in dict.fromkeys(f["subject"] for f in facts if f["kind"] == "skill"):
        skills.append(resolve_skill(name, [f for f in facts if f["kind"] == "skill" and f["subject"] == name],
                                    student, kb))
    goal = [f for f in facts if f["kind"] == "goal"][-1]          # history is kept; the latest goal counts
    hours = None
    for f in facts:
        m = HOURS_RE.search(f["value"]) if f["kind"] == "preference" else None
        if m:
            hours = int(m.group(1))
    return {
        "skills": skills,
        "gaps": [s["skill"] for s in skills if s["level"] == "gap"],
        "strengths": [s["skill"] for s in skills if s["level"] == "strength"],
        "unverified": [s["skill"] for s in skills if s["level"] == "unverified"],
        "conflicts": [s for s in skills if s["status"] == "conflict"],
        "goal": goal["value"],
        "goal_source": goal["source"],
        "goal_needs": goal_needs(goal["value"], kb),
        "self_study_hours": hours,
        "preference_tags": preference_tags(facts, kb),
    }
