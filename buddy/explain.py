"""Turn reason codes into plain English.

The planner decides WHAT and attaches reason codes; this module only says WHY.
The template text here is the deterministic fallback (and the offline mode).
"""

# One sentence per reason code. Fields: {arg} (text after the colon), {code},
# {semester}, {arg_title}, {arg_grade}, {code_grade}, {overlap}, {spi}, {spi_sem}.
TEMPLATES = {
    "CORE": "Compulsory Mechanical core course in Semester {semester}.",
    "UNLOCKS": "It is the official prerequisite for {arg_title}.",
    "CLOSES_GAP": "It covers {arg}, one of your gaps.",
    "GOAL": "It builds {arg}, which your ML goal needs.",
    "ONLY_OPTION": "It is the only {arg} course in the knowledge base for this semester.",
    "AVOIDS_OVERLAP": "Chosen instead of {arg}, which mostly repeats a core course you take anyway.",
    "OVERLAPS": "Trade-off: it shares topics with {arg} ({overlap}).",
    "REQUESTED": "You asked for this course.",
    "ALSO_OFFERED": "Alternative: it also runs in Semester {arg}, if you want a lighter semester now.",
    "WEAK_BACKGROUND": "Warning: it relies on {arg}, where your grade was {arg_grade}.",
    "MISSING_BACKGROUND": "Warning: {arg} is recommended background and is not in your plan before it.",
    "REVISES": "Self-study (no credit): revise the {arg} topics of the {code} syllabus.",
    "HOURS": "About {arg} hours a week of your free time.",
    "CONFLICT": "You said you are strong in {arg}, but your {code} grade ({code_grade}) counts for more, "
                "so the plan treats it as a gap.",
    "COMPLETED": "Already completed (grade {arg}), so it is not planned again.",
    "REPEATS": "Skipped: it repeats {arg_title}, which is already in your path.",
    "CHOSEN_INSTEAD": "{arg} fills this slot instead.",
    "NO_FREE_OVERLOAD_SEMESTER": "No semester left with a free overload place.",
    "WOULD_HELP": "It would have helped with {arg}.",
    "PLANNED_IN": "Best valid option: it is planned in Semester {arg} instead.",
    "COVERED_BY": "Meanwhile {arg_title} (core) covers similar ground: {overlap}.",
    "IF_SPI": "Possible in Semester {spi_sem} if your average SPI until then is at least {spi}.",
}


def course_title(code, kb):
    c = kb["courses"].get(code)
    return f"{code} {c['title']}" if c else code


def overlap_evidence(a, b, kb):
    for x, y in ((a, b), (b, a)):
        for o in kb["courses"].get(x, {}).get("overlaps_with", []):
            if o["course"] == y:
                return o["evidence"]
    return "similar topics"


def grade_of(code, student):
    return next((c["grade"] for c in student["completed_courses"] if c["code"] == code), "?")


def reason_text(reason, entry, kb, student):
    """One sentence for one reason code such as 'UNLOCKS:ME3101'. Unknown codes give ''."""
    key, _, arg = reason.partition(":")
    if key not in TEMPLATES:
        return ""
    code = entry["code"]
    spi, _, spi_sem = arg.partition(":")
    return TEMPLATES[key].format(
        arg=arg, code=code, semester=entry.get("semester"),
        arg_title=course_title(arg, kb), arg_grade=grade_of(arg, student),
        code_grade=grade_of(code, student), overlap=overlap_evidence(code, arg, kb),
        spi=spi, spi_sem=spi_sem)


def template_why(entry, kb, student, keys=("reasons",)):
    """All the sentences for a plan item, skip or not-possible entry."""
    parts = [reason_text(r, entry, kb, student) for k in keys for r in entry.get(k, [])]
    return " ".join(p for p in parts if p)


def conflict_notice(skill):
    """Polite message when the higher-trust source overrules the student."""
    claim = next((e["value"] for e in skill["overruled"] if e["source"] == "self_declared"), None)
    decider = next(e for e in skill["evidence"] if e["source"] == skill["decided_by"])
    if claim:
        return (f"You told me \"{claim}\", and that may well be true today. But your {skill['decided_by']} "
                f"record ({decider['value']}) is stronger evidence, so I plan {skill['skill']} as a gap "
                f"for now, with self-study to close it.")
    return (f"Your evidence for {skill['skill']} disagrees; I go with the {skill['decided_by']} "
            f"result ({decider['value']}).")
