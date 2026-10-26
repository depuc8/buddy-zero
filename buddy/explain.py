"""Turn reason codes into plain English.

The planner decides WHAT and attaches reason codes; this module only says WHY.
Templates are the deterministic version (and the fallback / offline mode);
llm_whys() asks the LLM to rewrite them in a friendlier voice and validates it.
"""
import re

from buddy.context import build_context

CODE_RE = re.compile(r"\b[A-Z]{2}\d{4}\b")
CLOSES_WORDS = re.compile(r"\b(clos|fill)(es|s|ed|ing)?\b[^.]{0,60}\bgaps?\b", re.IGNORECASE)   # "closes ... gap"

# One sentence per reason code. Fields: {arg} (text after the colon), {code},
# {semester}, {arg_title}, {arg_grade}, {code_grade}, {overlap}, {spi}, {spi_sem}.
TEMPLATES = {
    "CORE": "Compulsory Mechanical core course in Semester {semester}.",
    "UNLOCKS": "It is the official prerequisite for {arg_title}.",
    "CLOSES_GAP": "It covers several {arg} topics, one of your gaps.",
    "HELPS_WITH_GAP": "It touches on {arg}, one of your gaps, so it helps with it a little.",
    "GOAL": "It builds {arg}, which your ML goal needs.",
    "ONLY_OPTION": "It is the only {arg} course in the knowledge base for this semester.",
    "AVOIDS_OVERLAP": "Chosen instead of {arg}, which mostly repeats a core course you take anyway.",
    "OVERLAPS": "Trade-off: it shares topics with {arg} ({overlap}).",
    "REQUESTED": "You asked for this course.",
    "HANDS_ON": "It has {arg} practical hours a week, which fits your hands-on preference.",
    "ALSO_OFFERED": "Alternative: it also runs in Semester {arg}, if you want a lighter semester now.",
    "WEAK_BACKGROUND": "Warning: it relies on {arg}, where your grade was {arg_grade}.",
    "MISSING_BACKGROUND": "Warning: {arg} is recommended background and is not in your plan before it.",
    "REVISES": "Self-study (no credit): revise the {arg} topics of the {code} syllabus.",
    "HOURS": "About {arg} hours a week of your free time.",
    "CONFLICT": "You said you are strong in {arg}, but your {code} grade ({code_grade}) counts for more, "
                "so the plan treats it as a gap.",
    "COMPLETED": "Already completed (grade {arg}), so it is not planned again.",
    "REVISED_IN_SELF_STUDY": "Not re-registered (already passed); revision is in self-study below.",
    "REPEATS": "Skipped: it repeats {arg_title}, which is already in your path.",
    "CHOSEN_INSTEAD": "{arg} fills this slot instead.",
    "NO_FREE_OVERLOAD_SEMESTER": "No semester left with a free overload place.",
    "WOULD_HELP": "It would have helped with {arg}.",
    "PLANNED_IN": "Best valid option: it is planned in Semester {arg} instead.",
    "COVERED_BY": "Meanwhile {arg_title} (core) covers similar ground: {overlap}.",
    "IF_SPI": "Possible in Semester {spi_sem} if your average SPI until then is at least {spi}.",
    "IF_SPI_APPROVAL": "Also possible in Semester {spi_sem} with an average SPI of at least {spi}, but only with "
                       "DAPC approval (it would go over the usual lecture-course limit).",
    "EARLIER_WITH_APPROVAL": "Semester {arg} is also possible with DAPC approval (it would go over the usual "
                             "lecture-course limit).",
    "EARLIER_BESIDE_OVERLAP": "Semester {semester} is preferred because in Semester {arg} it would sit beside the "
                              "core course it overlaps.",
}


# Slot-specific wording for ONLY_OPTION. The Maths IDE-II names are not KB courses (they are not open
# routes we model); they are quoted from the curriculum's Maths IDE-II list, CUR p.44, as checked by hand.
SLOT_NOTES = {
    "IDE-II": "No ML-related IDE-II is available to you: the CSE IDE-II is Computer Graphics, and the Maths IDE-II "
              "options are Computational Commutative Algebra and PDEs (CUR p.44). CS3106 fills the slot; choose any "
              "IDE-II you prefer.",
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


# Bullets for the "Best options:" list of a not-possible entry (one per alternative code).
OPTION_TEMPLATES = {
    "COVERED_BY": "now: {arg} (core) covers similar ground: {overlap}",
    "IF_SPI": "Semester {spi_sem}, with an average SPI of at least {spi} until then",
    "IF_SPI_APPROVAL": "Semester {spi_sem}, with an average SPI of at least {spi} and DAPC approval",
    "PLANNED_IN": "Semester {arg}: it is already planned there",
}


def reason_text(reason, entry, kb, student, templates=None):
    """One sentence for one reason code such as 'UNLOCKS:ME3101'. Unknown codes give ''."""
    templates = templates or TEMPLATES
    key, _, arg = reason.partition(":")
    if key == "ONLY_OPTION" and arg in SLOT_NOTES and templates is TEMPLATES:
        return SLOT_NOTES[arg]
    if key not in templates:
        return ""
    code = entry["code"]
    spi, _, spi_sem = arg.partition(":")
    return templates[key].format(
        arg=arg, code=code, semester=entry.get("semester"),
        arg_title=course_title(arg, kb), arg_grade=grade_of(arg, student),
        code_grade=grade_of(code, student), overlap=overlap_evidence(code, arg, kb),
        spi=spi, spi_sem=spi_sem)


def framing_sentence(llm_text):
    """At most one LLM sentence of framing, and it must not restate numbers (code shows those)."""
    if not llm_text:
        return None
    first = re.split(r"(?<=[.!?])\s+", llm_text.strip())[0]
    return None if re.search(r"\d", first) else first


def not_possible_lines(entry, kb, student, llm_text=None):
    """Not-possible entries: the reasons and the best options are code bullets (each number once);
    the LLM adds at most one framing sentence. Without options, the template reason text is used."""
    options = [reason_text(a, entry, kb, student, OPTION_TEMPLATES) for a in entry.get("alternatives", [])]
    options = [o for o in options if o]
    lines = (["Best options:"] + [f"  - {o}" for o in options]) if options else []
    framing = framing_sentence(llm_text)
    if framing:
        lines.append(framing)
    elif not options:
        extra = template_why(entry, kb, student)
        if extra:
            lines.append(extra)
    return lines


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
                f"for now, with self-study to work on it.")
    return (f"Your evidence for {skill['skill']} disagrees; I go with the {skill['decided_by']} "
            f"result ({decider['value']}).")


def item_key(entry):
    """Stable id for a plan entry, used to match LLM explanations to entries."""
    return f"{entry['code']}@{entry.get('semester')}:{entry.get('slot', 'not-possible')}"


def explain_rows(entries, kb, student):
    return [{"key": item_key(e), "code": e["code"], "title": e.get("title"), "semester": e.get("semester"),
             "slot": e.get("slot", "not possible"),
             "reasons": e.get("reasons", []) + e.get("alternatives", []),
             "problems": e.get("problems", []), "topics": e.get("topics", []),
             "facts": template_why(e, kb, student, ("reasons", "alternatives"))} for e in entries]


def explain_entries(entries, diag, kb, student, llm):
    """LLM text for the given entries, as {key: text}. {} = use the templates.

    The whole reply is rejected (-> templates) if a key is missing or any text
    names a course code that was not in what we sent.
    """
    rows = explain_rows(entries, kb, student)
    messages = build_context("explain", rows=rows, diag=diag)
    allowed = set(CODE_RE.findall(messages[1]["content"]))
    keys = [r["key"] for r in rows]

    def validate(reply):
        missing = [k for k in keys if not isinstance(reply.get(k), str) or not reply[k].strip()]
        if missing:
            return f"missing keys {missing}"
        bad = sorted({c for k in keys for c in CODE_RE.findall(reply[k])} - allowed)
        if bad:
            return f"unknown course codes {bad}"
        overclaims = [r["key"] for r in rows if not any(x.startswith("CLOSES_GAP") for x in r["reasons"])
                      and CLOSES_WORDS.search(reply[r["key"]])]
        return f"says 'closes' for a course that only helps: {overclaims}" if overclaims else None

    reply = llm.ask("explain", messages, want_json=True, validate=validate)
    return {k: reply[k].strip() for k in keys} if reply else {}


def llm_whys(plan, kb, student, llm):
    """Explain the plan items and the student's refused request."""
    entries = plan["items"] + [n for n in plan["not_possible"] if n.get("requested")]
    return explain_entries(entries, plan["diagnosis"], kb, student, llm)
