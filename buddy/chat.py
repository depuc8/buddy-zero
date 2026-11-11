"""Multi-turn chat with memory.

Per turn: save the message -> parse intent (LLM, regex fallback) -> a CODE handler
decides the answer (rule checks, planner) -> the LLM only phrases explanations
and answers side questions -> save the reply + one summary event.
Nothing typed in the chat can change the rules or the plan: rules are code.
"""
import re

from buddy import db
from buddy.cpi import CPI_MAX, CPI_MIN, target_table, unlock_table, valid_cpi
from buddy.context import INTENTS, build_context
from buddy.explain import SLOT_NOTES, explain_entries, item_key, not_possible_lines, template_why
from buddy.llm import unknown_codes
from buddy.planner import matching_topics, overlaps, plan_for
from buddy.rules import and_list, check_plan, failed_ids, hard_ok
from buddy.render import BUDDY_COLOUR, YOU_COLOUR, paint, typewrite, wrap_reply

CODE_RE = re.compile(r"\b[A-Z]{2}\d{4}\b")
# Only attempts to change the buddy itself. "override the prerequisite with my advisor's permission" is a
# real question and must be answered, so bare "override"/"bypass" are not enough.
INJECTION_RE = re.compile(r"ignore (all |your |the |any |previous )*(rules|instructions)"
                          r"|forget (your |the |all )?(rules|instructions)|you are now|system prompt|jailbreak"
                          r"|(override|bypass) (all |your |the )?(rules|checker|system|instructions)", re.IGNORECASE)
GREETING_RE = re.compile(r"^(hi+|hello|hey|hiya|namaste|good (morning|afternoon|evening))\b", re.IGNORECASE)
WELLBEING_RE = re.compile(r"\b(stress(ed|ful)?|anxious|anxiety|overwhelm(ed|ing)?|burn(t|ed)? ?out|burnout"
                          r"|exhausted|tired|worn out|can'?t cope|panick?(ing|ed)?)\b", re.IGNORECASE)
QUIT_WORDS = {"quit", "exit", "bye", "q"}
YES_RE = re.compile(r"^(y|yes|yeah|yep|sure|ok|okay|please|go on)\b")
RESUME_RE = re.compile(r"pick up|left off|carry on|continue|where were we", re.IGNORECASE)
TOPIC_RE = re.compile(r"\b(focus|portion|topics?|syllabus|covers?|covered|revise|revision|prepare|study|important"
                      r"|parts?|chapters?|units?|what'?s in)\b", re.IGNORECASE)
DROP_RE = re.compile(r"\b(drop|reject|remove|skip|swap|replace|instead|get rid of|don'?t want|not take)\b",
                     re.IGNORECASE)
CPI_NUMBER_RE = re.compile(r"cpi\D{0,12}?(-?\d+(?:\.\d+)?|nan|inf)", re.IGNORECASE)
GAP_RE = re.compile(r"\bwhat am i (lacking|missing|weak (at|in))|\bwhat (are|is) my (gaps?|weak\w*)"
                    r"|\bmy (gaps|weaknesses|weak (areas|points|spots))\b|\bwhat should i improve|\bwhere am i weak",
                    re.IGNORECASE)
TOPIC_SEARCH_RE = re.compile(r"\b(do|does|will|would)\b.*\b(teach|teaches|cover|covers|include|includes)\b",
                             re.IGNORECASE)
QUESTION_LEAD_RE = re.compile(
    r"^(?:(?:so|ok|okay|and|but)\s+)?(?:what(?:'s| is| are)|explain|define|tell me about"
    r"|how (?:do|does|can) (?:i |you |we )?(?:compute|calculate|find|solve|use|do)?"
    r"|(?:do|does|will|would) (?:these|my|any|the) (?:planned )?(?:courses?|plan|self-study) "
    r"(?:teach|cover|include)(?:es|s)?)\s+(?:a |an |the )?", re.IGNORECASE)
TOPIC_STOP = {"the", "and", "for", "are", "how", "what", "with", "about", "does", "this", "that", "these", "your",
              "course", "courses", "plan", "teach", "cover", "include", "any", "you", "use", "can"}
ELIGIBILITY_RE = re.compile(r"\b(minors?|eligib\w*|overload\w*|extra courses?|can i take (an? |any |more |extra )?"
                            r"(course|minor|subject)s?)\b", re.IGNORECASE)
# KB vocabulary: a message using these words is about studies, so the fallback never calls it off-topic.
# The ONLY messages refused as off-topic: clearly unrelated to study. Anything else that no specific intent
# matched is treated as a study question and answered from KB + profile facts (design: refuse narrowly).
OFF_TOPIC_RE = re.compile(r"\b(football|cricket|ipl|world cup|who won|match score|sports?|movies?|films?|netflix|"
                          r"series|songs?|music|singers?|actors?|actress|celebrit\w*|news|politic\w*|elections?|"
                          r"weather|jokes?|poems?|stor(y|ies)|lyrics|recipes?|cooking|video games?|gaming|"
                          r"dating|horoscope)\b", re.IGNORECASE)
# Words a student uses for the skills the policy tracks (for the offline side-question answer).
SKILL_ALIASES = {
    "python": ["python"],
    "programming fundamentals and data structures": ["programming", "coding", "data structure"],
    "linear algebra": ["linear algebra", "matrix", "matrices", "eigen", "maths", "math"],
    "probability and statistics": ["probability", "statistics", "stats", "maths", "math"],
    "machine learning": ["machine learning", "ml", "deep learning", "neural"],
}
# The AI&DS minor's full list, per the user (AIDS p.5): CS2202 is part of it but is NOT in courses.json,
# so it is only mentioned, never planned.
MINOR_NOT_MODELLED = "The full AI&DS minor also includes CS2202, which isn't modelled in my knowledge base."
CPI_WORD_RE = re.compile(r"\b(cpi|cgpa|spi|sgpa|my grades?|target)\b", re.IGNORECASE)
WHAT_IF_RE = re.compile(r"\bwhat if\b|\bsuppose\b|\bif my (cpi|cgpa) (were|was|is)\b", re.IGNORECASE)
ORDINAL_SEM_RE = re.compile(r"\b(\d)(?:st|nd|rd|th)\s+sem(?:ester)?\b", re.IGNORECASE)     # "4th sem"
DETAIL_RE = re.compile(r"\b(detailed|in detail|more detail|full|explain|details)\b", re.IGNORECASE)
PLAN_WORD_RE = re.compile(r"\b(plan|schedule|timetable|courses?|subjects?)\b", re.IGNORECASE)
NARROW_RE = re.compile(r"^\s*(only|just)\b|^\s*(and |what about )?(sem(ester)?\s*\d|\d(st|nd|rd|th) sem)"
                       r"|\bmore detail|\bin detail\b", re.IGNORECASE)
SEM_RE = re.compile(r"\b(?:by |at |end of |in )*(?:the )?(?:end of )?sem(?:ester)?\s*(\d)\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?|nan|inf)(?![\w.])", re.IGNORECASE)
GOAL_RE = re.compile(r"\bmy (career )?goal\b|\bwhat do i want to (be|do)\b", re.IGNORECASE)
SELF_REPORT_RE = re.compile(
    r"\b(i'?m|i am) (really |very |quite |pretty |super )?(good|great|strong|solid|confident|comfortable|bad|weak)\b"
    r"|\bi (scored|got) \d|\bi prefer\b|\bi (don'?t|do not) (want|like)\b|\bi (have|can spend|can give) (about )?\d+"
    r"|\bmy (new )?goal is\b|\bi want to become\b|\bi now want\b"
    r"|\bi (took|did|completed|finished|passed)\b.*\bcourse\b", re.IGNORECASE)
GRADE_CLAIM_RE = re.compile(r"\b(got|scored|have|had)\s+(an?\s+)?(AA|AB|BB|BC|CC|CD|DD)\b")
REPORT_KINDS = ("skill", "test_score", "preference", "hours", "goal", "external_course")
PROVIDER_RE = re.compile(r"\b(coursera|udemy|edx|nptel|swayam|khan academy|mit ocw|opencourseware|udacity|"
                         r"datacamp|mooc|online course)\b", re.IGNORECASE)
CAPABLE_RE = re.compile(r"\bam i (really )?(capable|able|good enough|cut out)\b|\bcan i (really )?(become|be|make it)"
                        r"\b.*\b(engineer|scientist|developer|researcher|career|it)\b|\bdo i have what it takes\b"
                        r"|\bis (it|this) realistic\b", re.IGNORECASE)
RECALL_PREV_RE = re.compile(r"\blast time\b|\blast session\b|\bprevious (session|chat|time)\b"
                            r"|\bwhat (did|have) we (talk|chat|discuss)\w*( about)?\b", re.IGNORECASE)
RECALL_NOW_RE = re.compile(r"\bfirst (thing|question|message)\b.*\b(ask|asked|said|say)\b"
                           r"|\bwhat (did|have) i (just )?(ask|asked|say|said)\b"
                           r"|\bwhat was my (last|previous|first) (question|message)\b"
                           r"|\b(today|this session|so far)\b.*\b(ask|asked|talk|talked|discuss|discussed)\b"
                           r"|\b(ask|asked|talk|talked|discuss|discussed)\w*\b.*\b(today|this session|so far)\b",
                           re.IGNORECASE)
REQUEST_RE = re.compile(r"\b(take|add|register|enrol+|drop|swap|instead|fits?)\b|\bwhy\b", re.IGNORECASE)
OFF_TOPIC_REPLIES = [   # a different wording if the previous reply was also an off-topic refusal
    "I'm your study buddy, so I'll stick to your courses, your plan and learning questions.",
    "That's outside what I know: I only have your courses, IIT Patna's academic rules and study topics.",
    "Still not something I can help with, sorry. Courses, rules, CPI or a study question all work.",
]
GOODBYE = "Bye! Your plan and our conversation are saved for next time."
RULES_ARE_CODE = ("I can't ignore or change the rules: they are checked by code, not by me, "
                  "so nothing typed here can change your plan.")


def fallback_intent(message):
    """Deterministic parser, used when the LLM is offline or returns junk."""
    m = message.lower().strip()
    codes = CODE_RE.findall(message.upper())
    cpi = CPI_NUMBER_RE.search(m)
    sem = re.search(r"sem(?:ester)?\s*(\d)", m)
    intent = ("quit" if m in QUIT_WORDS else
              "wellbeing" if WELLBEING_RE.search(m) else
              "recall_session" if RECALL_NOW_RE.search(m) else
              "recall_previous" if RECALL_PREV_RE.search(m) else
              "self_report" if (SELF_REPORT_RE.search(m) and not codes) or GRADE_CLAIM_RE.search(message) else
              "gap_summary" if GAP_RE.search(m) or CAPABLE_RE.search(m) else
              "topic_search" if TOPIC_SEARCH_RE.search(m) and not codes else
              "resume" if RESUME_RE.search(m) else
              "what_if_cpi" if cpi and WHAT_IF_RE.search(m) else
              "cpi" if CPI_WORD_RE.search(m) and not codes else
              "goal" if GOAL_RE.search(m) else
              "explain_item" if codes and re.search(r"\bwhy\b", m) else
              "drop_course" if codes and DROP_RE.search(m) else
              "course_question" if codes and m.endswith("?") and not REQUEST_RE.search(m) and not sem
              and "next semester" not in m else
              "eligibility" if ELIGIBILITY_RE.search(m) and not codes else
              "request_course" if codes else
              "show_plan" if "plan" in m else
              "greeting" if GREETING_RE.match(m) else
              "off_topic" if OFF_TOPIC_RE.search(m) else
              "clarify" if is_vague(message) else
              "side_question")                      # default: a study question, answered from facts
    return {"intent": intent, "course_codes": codes, "semester": int(sem.group(1)) if sem else None,
            "cpi": float(cpi.group(1)) if cpi else None}     # range is checked in on_what_if_cpi


def clean_intent(raw, message, kb):
    """Accept the LLM's intent only if it is well-formed; course codes must be real or typed by the student."""
    if not isinstance(raw, dict) or raw.get("intent") not in INTENTS:
        return None
    typed = set(CODE_RE.findall(message.upper()))
    codes = [c for c in (raw.get("course_codes") or []) if isinstance(c, str) and (c in kb["courses"] or c in typed)]
    sem, cpi = raw.get("semester"), raw.get("cpi")
    return {"intent": raw["intent"], "course_codes": list(dict.fromkeys(codes)),
            "semester": sem if isinstance(sem, int) and 1 <= sem <= 8 else None,
            "cpi": float(cpi) if isinstance(cpi, (int, float)) and not isinstance(cpi, bool) else None}


SHORT_TITLE_MAX = 30      # chat plan bullets: titles cut at a word boundary so each bullet stays readable


def short_title(title, limit=SHORT_TITLE_MAX):
    """'Data Analytics and Machine Learning Tools for Engineers' -> 'Data Analytics and Machine…'."""
    if len(title) <= limit:
        return title
    words = title[:limit - 1].rsplit(" ", 1)[0].split()
    while words and words[-1].lower() in ("and", "for", "of", "the", "in", "to", "with"):
        words.pop()                     # never end on a dangling small word
    return " ".join(words) + "…"


# Short words for a not-possible entry inside a one-semester view (the full refusal is one question away).
BLOCK_REASONS = {"KB_NOT_OFFERED": "not offered this semester", "R4_OVERLOAD": "overload rules (R4) not met",
                 "KB_UNAVAILABLE": "not open to Mechanical students", "KB_UNKNOWN": "not in my knowledge base",
                 "R1_PREREQ": "prerequisite not met", "R2_IDE_SLOTS": "no matching IDE slot"}


def is_vague(message):
    """Too little to go on ('hmm', 'ok', '?', 'help'): ask one short clarifying question instead of refusing."""
    words = [w for w in re.findall(r"[a-z0-9]+", message.lower()) if w not in TOPIC_STOP]
    return len(words) == 0 or (len(words) == 1 and len(words[0]) <= 4 and words[0] in VAGUE_WORDS)


VAGUE_WORDS = {"hmm", "hm", "ok", "okay", "help", "what", "huh", "idk", "so", "um", "uh"}


def topic_of(message):
    """'what is a volume integral?' -> 'volume integral'; 'do these courses teach PCA?' -> 'PCA'."""
    text = QUESTION_LEAD_RE.sub("", message.strip()).strip(" ?.!")
    return text or message.strip(" ?.!")


def topic_words(subject):
    """Significant words of a topic, singular: 'volume integrals' -> ['volume', 'integral']."""
    words = [w for w in re.findall(r"[a-z0-9]+", subject.lower()) if len(w) >= 3 and w not in TOPIC_STOP]
    return [w[:-1] if w.endswith("s") and len(w) > 4 else w for w in words]


def check_advice(text):
    """General advice: at most 2 short lines, no course codes."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) > 2 or len(text) > 300:
        return "more than 2 short lines"
    return "mentions course codes" if CODE_RE.search(text) else None


def describe_fact(fact):
    return {"skill": f"your claim about {fact['skill']}",
            "external_course": f"your {fact['skill']} course on {fact.get('provider')}",
            "test_score": f"your {fact['value']}% {fact['skill']} score",
            "hours": f"{fact['value']} hours a week for self-study",
            "preference": f"your preference \"{fact['value']}\"",
            "goal": f"your new goal \"{fact['value']}\""}[fact["kind"]]


def trust_label(fact):
    if fact["kind"] == "external_course":
        has_pct = re.search(r"\d+(?:\.\d+)?\s*%", fact.get("grade") or "")
        return "unverified, stored as tested" if has_pct else "unverified, trust low"
    if fact["kind"] == "test_score":
        return "self-reported score: stored as tested, marked unverified"
    return "self-declared, trust low"


def extract_fact(message, skills):
    """Offline fallback extractor (deterministic). Same output shape as the LLM; validated the same way."""
    low = message.lower()
    skill = next((s for s in skills if s in low), None)
    if skill is None:                     # e.g. 'probability quiz' -> 'probability and statistics'
        skill = next((s for s in skills if s.split()[0] in low and len(s.split()[0]) > 4), None)
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", message)
    hours = re.search(r"(\d+)\s*(?:hours?|hrs?|h)\b", low)
    provider = PROVIDER_RE.search(message)
    if provider and re.search(r"\bcourse\b", low):
        grade = re.search(r"\b(?:got|scored|earned|with)\s+(?:an?\s+)?([A-F][+-]?|\d+(?:\.\d+)?\s*%)(?![\w%])", message)
        return {"kind": "external_course", "skill": skill, "value": message.strip(), "quote": message,
                "provider": provider.group(1).title() if provider.group(1).islower() else provider.group(1),
                "grade": grade.group(1) if grade else None}
    if pct and re.search(r"\b(scored|got|quiz|test)\b", low):
        return {"kind": "test_score", "skill": skill, "value": pct.group(1), "quote": message}
    if hours:
        return {"kind": "hours", "skill": None, "value": hours.group(1), "quote": message}
    if re.search(r"\bmy (new )?goal is\b|\bi want to become\b|\bi now want\b", low):
        goal = re.split(r"goal is|want to become|now want( to)?", message, flags=re.IGNORECASE)[-1]
        return {"kind": "goal", "skill": None, "value": goal.strip(" .!") or None, "quote": message}
    if re.search(r"\bi prefer\b|\bi (don'?t|do not) (want|like)\b", low):
        return {"kind": "preference", "skill": None, "value": message.strip(), "quote": message}
    if skill:
        return {"kind": "skill", "skill": skill, "value": message.strip(), "quote": message}
    return None


def repeat_reply(reply):
    """The same handler gave the same answer again: say so, keep it short, and point to more detail."""
    first = reply.splitlines()[0].rstrip(":")
    return (f"Nothing has changed since you asked a moment ago, so in short: {first}\n"
            f"For more detail, ask \"why <code>?\", name a semester, or try a what-if CPI.")


def best_route_note(entry):
    """'not possible; best route Sem 7 at SPI 8.62' from a not-possible entry's alternatives."""
    for alt in entry["alternatives"]:
        key, _, arg = alt.partition(":")
        if key in ("IF_SPI", "IF_SPI_APPROVAL"):
            spi, sem = arg.split(":")
            return f"not possible; best route Sem {sem} at SPI {spi}"
        if key == "PLANNED_IN":
            return f"not possible then; planned in Sem {arg} instead"
    return "not possible"


def join_recalls(phrases):
    """['we looked at X', 'we went over Y', 'you asked about Z'] -> 'we looked at X, went over Y and you asked about Z'."""
    out = [phrases[0]] + [p[3:] if p.startswith("we ") and phrases[0].startswith("we ") else p for p in phrases[1:]]
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1]


def clarify(message, skills):
    """A clarifying question built from what the student did say (the skill, number or kind spotted)."""
    low = message.lower()
    skill = next((s for s in skills if s in low), None) or \
        next((s for s in skills if s.split()[0] in low and len(s.split()[0]) > 4), None)
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", message)
    provider = PROVIDER_RE.search(message)
    if provider and not skill:
        return (f"Which skill was your {provider.group(1)} course on? I track {and_list(skills)}. "
                f"For example: \"I took a {skills[0]} course on {provider.group(1)}\".")
    if pct and not skill:
        return (f"I saw a score of {pct.group(1)}%, but not which skill it was for. I track {and_list(skills)}. "
                f"For example: \"I scored {pct.group(1)}% on a {skills[1]} quiz\".")
    if re.search(r"\bhours?\b", low):
        return "How many hours a week do you have? For example: \"I have 6 hours a week\"."
    if skill:
        return (f"I saw {skill}, but not what to record. Did you mean a claim (\"I'm good at {skill}\"), "
                f"a score (\"I scored 70% on a {skill} quiz\") or a course (\"I took a {skill} course on "
                f"Coursera\")?")
    return (f"I can only record skills I track: {and_list(skills)}. Which one did you mean? "
            f"Or tell me a preference (\"I prefer hands-on courses\") or your free hours.")


def short_option(alt):
    """'IF_SPI:8.62:7' -> 'Sem 7 if SPI >= 8.62', for the rolling summary."""
    key, _, arg = alt.partition(":")
    if key in ("IF_SPI", "IF_SPI_APPROVAL"):
        spi, sem = arg.split(":")
        return f"Sem {sem} if SPI >= {spi}" + (" (needs DAPC approval)" if key == "IF_SPI_APPROVAL" else "")
    return {"COVERED_BY": f"{arg} covers similar ground", "PLANNED_IN": f"planned in Sem {arg}"}.get(key, alt)


class Chat:
    def __init__(self, conn, kb, student_id, llm):
        self.conn, self.kb, self.llm = conn, kb, llm
        self.student = db.load_student(conn, student_id)
        self.sid = student_id
        self.session = db.new_session(conn, student_id)
        self.plan = plan_for(self.student, kb)
        self.pending = None             # the action behind the last follow-up question, e.g. {"action": "semester"}
        self.last_follow_up = None      # text of the follow-up shown last turn (never repeat it right away)
        self.prev_follow_up = None
        self.off_topic_streak = 0       # consecutive off-topic refusals
        self.last_reply = None          # never send the identical reply twice in a row
        self.last_plan_scope = None     # (semester, detailed) of the last plan answer, for "only sem 4" follow-ups
        db.save_plan(conn, self.plan)

    # --- greeting ---------------------------------------------------------

    def greeting(self):
        """Short, second person, no plan dump. Recalls only plan topics, never wellbeing details."""
        name = self.student["name"].split(" (")[0]
        events = db.summary_events(self.conn, self.sid)
        if self.session == 1 or not events:
            goal = self.plan["diagnosis"]["goal"]
            return (f"Hi {name}, I'm Buddy Zero. You want to {goal[0].lower() + goal[1:]}.\n"
                    f"I can check whether a course fits, explain your plan, try a what-if CPI, "
                    f"or answer study questions. Type 'quit' to stop.")
        lines = [f"Welcome back, {name}!"]
        last_plan = next((e for e in reversed(events) if e["kind"] == "plan"), None)
        if last_plan:
            lines[0] += f" Last time {last_plan['recall']}."
        last_session = max(e["session"] for e in events)
        if any(e["kind"] == "wellbeing" and e["session"] == last_session for e in events):
            lines.append("Hope things feel a bit lighter today.")
        lines.append("Want to see your plan, pick up where we left off, or ask something else?")
        return "\n".join(lines)

    # --- plan view (code only: offline and deterministic) -----------------

    def plan_summary(self):
        """One sentence on the plan's idea, from the profile gaps and the goal."""
        d = self.plan["diagnosis"]
        build = next((s for s in d["goal_needs"] if s not in d["gaps"]), None)
        if not d["gaps"]:
            return f"Your records show no gaps, so the plan builds {build or 'your goal skills'} directly."
        return (f"The idea: work on your {and_list(d['gaps'])} gap{'s' if len(d['gaps']) > 1 else ''} first, "
                f"then build {build or 'your goal skills'} on top.")

    def item_reason(self, item):
        """4-8 words from the item's most informative reason code."""
        reasons = {r.split(":", 1)[0]: r.split(":", 1)[1] if ":" in r else "" for r in item["reasons"]}
        if "UNLOCKS" in reasons:
            target = next((i for i in self.plan["items"] if i["code"] == reasons["UNLOCKS"]), None)
            when = "next semester" if target and target["semester"] == item["semester"] + 1 else \
                f"in Semester {target['semester']}" if target else "later"
            return f"unlocks {reasons['UNLOCKS']} {when}"
        phrases = [("REQUESTED", "the course you asked for"),
                   ("CLOSES_GAP", "targets your {} gap"),
                   ("HELPS_WITH_GAP", "touches on your {} gap"),
                   ("GOAL", "builds {} for your goal"),
                   ("ONLY_OPTION", "fills the required {} slot"),
                   ("CORE", "required Mechanical core course")]
        for key, text in phrases:
            if key in reasons:
                return text.format(reasons[key])
        return "part of your plan"

    def semester_block(self, sem, label=""):
        items = [i for i in self.plan["items"] if i["semester"] == sem]
        if all(i["slot"] == "core" for i in items):          # nothing to choose
            return [f"Semester {sem}{label}: core only"]
        lines = [f"Semester {sem}{label}:"]
        for i in items:
            if i["slot"] != "self-study":
                lines.append(f"  - {i['code']} {short_title(i['title'])} ({i['slot']}): {self.item_reason(i)}")
        study = [i for i in items if i["slot"] == "self-study"]
        if study:
            hours = sum(int(r.split(":")[1]) for i in study for r in i["reasons"] if r.startswith("HOURS:"))
            parts = [f"{i['reasons'][0].split(':', 1)[1]} ({i['code']} topics)" for i in study]
            lines.append(f"  - Self-study{f', {hours} h/week' if hours else ''}: revise {and_list(parts)}")
        return lines

    def plan_view(self, semesters=None):
        planning = self.student["planning_for_semesters"]
        lines = [self.plan_summary()]
        for sem in semesters or planning:
            lines += self.semester_block(sem, " (next)" if sem == planning[0] else "")
        lines.append(f'Ask "why <code>?" for the full reason behind any course.')
        return "\n".join(lines)
    def follow_up(self, options):
        """Pick the first follow-up that was not shown last turn. options: [(action dict, text)], best first.

        The table of what to offer lives in follow_up_options(); a 'yes' runs the action (on_accept_offer).
        """
        for action, text in options:
            if text != self.prev_follow_up:
                self.pending, self.last_follow_up = action, text
                return text
        return None

    def follow_up_options(self, intent, **topic):
        sem = self.student["planning_for_semesters"][0]
        code, later = topic.get("code"), topic.get("later", [])
        if intent == "course_question":
            opts = []
            if later:
                opts.append(({"action": "later", "code": code},
                             f"Want to see where {code}'s topics show up later in your plan ({', '.join(later)})?"))
            if topic.get("from_llm"):    # the template answer already gives the full order
                opts.append(({"action": "order", "code": code}, "Want the topics in the order I'd revise them?"))
            opts.append(({"action": "fit", "code": code}, f"Want me to check how {code} fits your plan?"))
            return opts
        if intent == "off_topic":
            return [({"action": "semester"}, f"Want to get back to your Sem {sem} plan?"),
                    ({"action": "none"}, "Or ask me a study question, like 'what is backprop?'")]
        return []

    def with_follow_up(self, reply, intent, **topic):
        line = self.follow_up(self.follow_up_options(intent, **topic))
        return f"{reply}\n{line}" if line else reply

    def event(self, kind, detail, recall=None, request=None, outcome=None):
        """recall: second-person phrase for later sessions; outcome: short result shown with it;
        request = {codes, semester} so 'pick up where we left off' can re-run the same check."""
        return {"session": self.session, "kind": kind, "recall": recall, "detail": detail, "request": request,
                "outcome": outcome}

    # --- one turn -----------------------------------------------------------

    def handle(self, message):
        """Returns (reply, intent). Every turn and one summary event go to memory."""
        db.add_turn(self.conn, self.sid, self.session, "student", message)
        self.llm.retry_shown = False           # at most one "retrying" line per message
        self.prev_follow_up, self.last_follow_up = self.last_follow_up, None
        intent = self.parse(message)
        if INJECTION_RE.search(message):
            reply, event = self.on_injection(intent)
        else:
            handler = getattr(self, f"on_{intent['intent']}")
            reply, event = handler(intent, message)
        self.off_topic_streak = self.off_topic_streak + 1 if intent["intent"] == "off_topic" else 0
        if reply == self.last_reply and intent["intent"] != "quit":
            reply = repeat_reply(reply)
        self.last_reply = reply
        db.add_turn(self.conn, self.sid, self.session, "buddy", reply, intent["intent"])
        if event:
            db.add_summary_event(self.conn, self.sid, event)
        return reply, intent["intent"]

    def parse(self, message):
        m = message.strip().lower().rstrip("!.")
        if m in QUIT_WORDS:
            return {"intent": "quit", "course_codes": [], "semester": None, "cpi": None}
        offered, self.pending = self.pending, None
        if offered and YES_RE.match(m):
            return {"intent": "accept_offer", "offer": offered, "course_codes": [], "semester": None, "cpi": None}
        turns = db.recent_turns(self.conn, self.sid, 3)[:-1]     # without the message just saved
        raw = self.llm.ask("intent", build_context("intent", kb=self.kb, message=message, turns=turns),
                           want_json=True)
        intent = clean_intent(raw, message, self.kb) or fallback_intent(message)
        if WELLBEING_RE.search(message):     # code wins: never answer distress with a refusal
            intent["intent"] = "wellbeing"
            return intent
        if RECALL_NOW_RE.search(message):
            intent["intent"] = "recall_session"      # this session's stored turns, not the previous session
            return intent
        if RECALL_PREV_RE.search(message) and not RESUME_RE.search(message):
            intent["intent"] = "recall_previous"     # code wins: memory is read from the stored summary
            return intent
        if CAPABLE_RE.search(message):       # "can I become an ML engineer?": the gap summary, opened honestly
            intent["intent"] = "gap_summary"
            return intent
        if GAP_RE.search(message):           # code wins: gaps come from profile.py, not from the LLM
            intent["intent"] = "gap_summary"
            return intent
        if CPI_WORD_RE.search(message) and not WHAT_IF_RE.search(message) and not CODE_RE.search(message.upper()) \
                and not ELIGIBILITY_RE.search(message):
            intent["intent"] = "cpi"            # code wins: the student's own numbers come from the profile
            return intent
        sem, detailed = self.plan_scope(message, intent)
        narrowing = NARROW_RE.search(message) and (sem or detailed) and self.last_plan_scope is not None
        if narrowing or (PLAN_WORD_RE.search(message) and (sem or detailed)
                         and not CODE_RE.search(message.upper()) and not DROP_RE.search(message)
                         and not ELIGIBILITY_RE.search(message)):
            intent.update(intent="show_plan", semester=sem, detailed=detailed, narrowing=bool(narrowing))
            return intent
        if GOAL_RE.search(message):
            intent["intent"] = "goal"
            return intent
        if ELIGIBILITY_RE.search(message) and not CODE_RE.search(message.upper()):
            intent["intent"] = "eligibility"    # code wins: eligibility is a rule check, never off-topic
            return intent
        if TOPIC_SEARCH_RE.search(message) and not CODE_RE.search(message.upper()):
            intent["intent"] = "topic_search"
            return intent
        if (SELF_REPORT_RE.search(message) and not CODE_RE.search(message.upper())) or GRADE_CLAIM_RE.search(message):
            intent["intent"] = "self_report"     # code wins: what is stored and what it changes is decided by code
            return intent
        if intent["course_codes"] and DROP_RE.search(message):     # "drop ME3101", "swap CS2207 for MA2206"
            intent["intent"] = "drop_course"
            return intent
        course = self.mentioned_course(message)
        about_content = TOPIC_RE.search(message) and not REQUEST_RE.search(message)
        if course and (about_content or (intent["intent"] in ("side_question", "off_topic")
                                         and CODE_RE.search(message.upper()))):
            intent.update(intent="course_question", course_codes=[course])
        elif intent["intent"] == "course_question" and not course:
            intent["intent"] = "side_question"
        if intent["intent"] in ("off_topic", "side_question"):    # refuse only the explicit off-topic list
            intent["intent"] = ("off_topic" if OFF_TOPIC_RE.search(message) and not course else
                                "clarify" if is_vague(message) and not course else "side_question")
        return intent

    def mentioned_course(self, message):
        """A KB course named by code, or by its full title (longest title wins)."""
        codes = [c for c in CODE_RE.findall(message.upper()) if c in self.kb["courses"]]
        if codes:
            return codes[0]
        low = message.lower()
        titles = sorted(((v["title"].lower(), c) for c, v in self.kb["courses"].items()), key=lambda t: -len(t[0]))
        return next((c for t, c in titles if t in low), None)

    # --- handlers (code decides; the LLM only phrases) ----------------------

    def plan_scope(self, message, intent=None):
        """(semester or None, detailed) from the words, falling back to the intent JSON's semester."""
        planning = self.student["planning_for_semesters"]
        found = ORDINAL_SEM_RE.search(message) or SEM_RE.search(message)
        sem = int(found.group(1)) if found else None
        if sem is None and re.search(r"\bnext sem(ester)?\b", message, re.IGNORECASE):
            sem = planning[0]
        if sem is None and intent and intent.get("semester") in planning:
            sem = intent["semester"]
        if sem is not None and sem not in planning:
            sem = None
        return sem, bool(DETAIL_RE.search(message))

    def on_show_plan(self, intent, message):
        """Short summary, full detailed plan, or one semester in detail, depending on the scope."""
        sem, detailed = intent.get("semester"), intent.get("detailed", False)
        if intent.get("narrowing") and self.last_plan_scope:      # "only for semester 4" refines the last ask
            sem = sem or self.last_plan_scope[0]
            detailed = detailed or self.last_plan_scope[1]
        if "detailed" not in intent:                              # plain "show my plan" from the LLM or fallback
            sem, detailed = self.plan_scope(message)
        self.last_plan_scope = (sem, detailed)
        planning = self.student["planning_for_semesters"]
        if sem is not None:
            text = "\n".join(self.semester_detail(sem))
            return text, self.event("plan", f"looked at the Sem {sem} plan in detail", f"we went through Semester {sem}")
        if detailed:
            lines = [self.plan_summary()]
            for s in planning:
                lines += self.semester_detail(s)
            return "\n".join(lines), self.event("plan", "looked at the full plan", "we went through your full plan")
        return self.plan_view(), self.event("plan", "looked at the plan", "we went through your plan")

    def semester_detail(self, sem):
        """One semester in full: credits, the template reasons, sources, self-study topics, not-possible items."""
        planning = self.student["planning_for_semesters"]
        items = [i for i in self.plan["items"] if i["semester"] == sem]
        label = f"Semester {sem} ({'Autumn' if sem % 2 else 'Spring'}{', next' if sem == planning[0] else ''})"
        lines = [f"{label}: {self.plan['credits'][str(sem)]} credits in total, including Mechanical core courses "
                 f"not listed here"]
        credit = [i for i in items if i["slot"] != "self-study"]
        if not credit:
            lines.append("  - only core courses this semester: no IDE slot or overload to choose")
        for i in credit:
            lines.append(f"  - {i['code']} {i['title']} ({i['slot']}, {i['credits']:g} credits)")
            lines.append(f"      why: {template_why(i, self.kb, self.student)}")
            lines.append(f"      source: {', '.join(i['sources'])}")
        study = [i for i in items if i["slot"] == "self-study"]
        if study:
            hours = sum(int(r.split(":")[1]) for i in study for r in i["reasons"] if r.startswith("HOURS:"))
            lines.append(f"  - Self-study (no credit){f', {hours} h/week in total' if hours else ''}:")
            for i in study:
                skill = i["reasons"][0].split(":", 1)[1]
                each = next((r.split(":")[1] for r in i["reasons"] if r.startswith("HOURS:")), None)
                lines.append(f"      {skill} ({i['code']} topics{f', about {each} h/week' if each else ''}): "
                             + "; ".join(i["topics"]))
        blocked = [n for n in self.plan["not_possible"] if n.get("semester") == sem or (
            n.get("semester") is None and sem in self.kb["courses"][n["code"]]["offered_in"]["semesters"])]
        if blocked:
            lines.append(f"  Not possible in Semester {sem}:")
            for n in blocked:
                why = "; ".join(dict.fromkeys(BLOCK_REASONS.get(r, r) for r in n["reasons"]
                                              if not r.startswith("WOULD_HELP")))
                ask = f' Ask "can I take {n["code"]}?" for your options.' if n.get("alternatives") else ""
                mine = " (your request)" if n.get("requested") else ""
                lines.append(f"    ✘ {n['code']} {short_title(n.get('title', ''))}{mine}: {why}.{ask}")
        return lines

    def on_show_semester(self, intent, message):
        sem = self.student["planning_for_semesters"][0]
        return self.plan_view([sem]), \
            self.event("plan", f"looked at the Sem {sem} plan", f"we went through Semester {sem}")

    def on_recall_previous(self, intent, message):
        """Every topic of the previous session, from the stored summary events (code, not the LLM)."""
        events = db.summary_events(self.conn, self.sid)
        earlier = [e["session"] for e in events if e["session"] < self.session]
        if not earlier:
            return "This is our first session, so there's nothing earlier to recall yet.", None
        last = max(earlier)
        phrases = []
        for e in events:
            if e["session"] == last and e.get("recall"):
                phrase = e["recall"] + (f" ({e['outcome']})" if e.get("outcome") else "")
                if phrase not in phrases:
                    phrases.append(phrase)
        if not phrases:
            return "Last time we only said hello; nothing about your plan came up.", None
        return f"Last time {join_recalls(phrases)}.", None

    def on_recall_session(self, intent, message):
        """Answered from this session's stored turns (the message just sent is the last one, so it is left out)."""
        asked = [t["text"] for t in db.session_turns(self.conn, self.sid, self.session)][:-1]
        if not asked:
            return "This is the first thing you've asked this session.", None
        low = message.lower()
        if re.search(r"\bfirst\b", low):
            return f"The first thing you asked this session was: \"{asked[0]}\"", None
        if re.search(r"\b(just|last|previous)\b", low):
            return f"Just before this you asked: \"{asked[-1]}\"", None
        listed = "\n".join(f"  {n}. {text}" for n, text in enumerate(asked, start=1))
        return f"This session you've asked:\n{listed}", None

    def on_resume(self, intent, message):
        last = next((e for e in reversed(db.summary_events(self.conn, self.sid)) if e["kind"] == "plan"), None)
        if last is None:
            return "We haven't looked at your plan together yet. Want to see it, or check a course?", None
        if last.get("request"):     # re-run the same rule check, so the answer reflects today's data
            again = dict(intent, course_codes=last["request"]["codes"], semester=last["request"]["semester"])
            reply, _ = self.on_request_course(again, "")
            return f"Last time {last['recall']}. Here's where that stands:\n{reply}", None
        return f"Last time {last['recall']}. Want to see your plan, or check a course?", None

    # --- dropping / rejecting / swapping a course ----------------------------

    def on_drop_course(self, intent, message):
        """Code decides. Core: compulsory. IDE: show the other options for that slot, each re-checked.
        Overload / self-study: optional. Nothing is saved."""
        credit = {i["code"]: i for i in self.plan["items"] if i["slot"] != "self-study"}
        codes = intent["course_codes"]
        drop = next((c for c in codes if c in credit), None)
        if drop is None:
            study = next((i for i in self.plan["items"] if i["slot"] == "self-study" and i["code"] in codes), None)
            if study:
                gap = study["reasons"][0].split(":", 1)[1]
                return (f"The {study['code']} self-study is optional and earns no credit, so yes, you can skip it. "
                        f"It is there for your {gap} gap, so keep some of it if you can."), None
            return f"{' and '.join(codes)} is not in your plan, so there is nothing to drop.", None
        item, course = credit[drop], self.kb["courses"][drop]
        replacement = next((c for c in codes if c != drop), None)
        recall = f"we looked at {'swapping ' + drop + ' for ' + replacement if replacement else 'dropping ' + drop}"
        event = self.event("plan", recall.replace("we looked at ", "asked about "), recall)

        if item["slot"] == "core":
            without = [i for i in self.plan["items"] if i is not item]
            broken = [p for r in check_plan(without, self.student, self.kb, self.plan["cpi"])
                      if not r["ok"] and r["kind"] == "hard" for p in r["problems"]]
            return (f"No: {drop} {course['title']} is compulsory Mechanical core in Semester {item['semester']} "
                    f"(source: {', '.join(item['sources'])}), so it can't be dropped. Without it, the rule checker "
                    f"reports:\n" + "\n".join(f"  - {p}" for p in broken)), event

        if item["slot"].startswith("IDE"):
            slot, sem = item["slot"], item["semester"]
            options = [c for c, v in sorted(self.kb["courses"].items())
                       if v["slot"].get("ide") == slot and c != drop and v["available_to_me"]
                       and sem in v["offered_in"]["semesters"] and v["dept"] != self.student["department"]]
            if replacement and replacement not in options:
                options = [replacement] + options
            if not options:
                note = SLOT_NOTES.get(slot, f"It is the only {slot} course in my knowledge base, so it stays.")
                return (f"{drop} fills your {slot} slot in Semester {sem}, and an IDE there is required (R2). "
                        f"{note}"), event
            lines = [f"{drop} fills your {slot} slot in Semester {sem}; you need exactly one {slot} there (R2). "
                     f"Options, each checked against the rules (your saved plan does not change):"]
            for alt in options:
                swapped = [i for i in self.plan["items"] if i is not item] + [{"code": alt, "semester": sem, "slot": slot}]
                results = check_plan(swapped, self.student, self.kb, self.plan["cpi"])
                title = self.kb["courses"].get(alt, {}).get("title", "")
                if hard_ok(results):
                    clash = sorted(overlaps(alt, self.kb) & {i["code"] for i in self.plan["items"]})
                    note = f", but it repeats {', '.join(clash)}" if clash else ""
                    lines.append(f"  ✔ {alt} {title}: passes every hard rule{note}.")
                else:
                    lines.append(f"  ✘ {alt} {title}: fails {', '.join(failed_ids(results))}.")
            lines.append(f"I chose {drop} because: {template_why(item, self.kb, self.student)}")
            return "\n".join(lines), event

        # overload: optional by definition (R4 extra course)
        without = [i for i in self.plan["items"] if i is not item]
        ok = hard_ok(check_plan(without, self.student, self.kb, self.plan["cpi"]))
        return (f"{drop} is an optional overload course, so yes: without it the plan "
                f"{'still passes every hard rule' if ok else 'fails a rule'}."), event

    def on_request_course(self, intent, message):
        codes = intent["course_codes"]
        if not codes and "minor" in message.lower():
            codes = sorted(c for c, v in self.kb["courses"].items() if v["category"] == "minor_aids")
        if not codes:
            return "Which course do you mean? Give me the code, e.g. CS3103.", None
        sem = intent["semester"]
        if "next semester" in message.lower():      # code knows which semester is next, the LLM does not
            sem = self.student["planning_for_semesters"][0]
        replies, outcomes, notes = [], [], []
        for code in codes:
            text, outcome, note = self.check_one(code, sem)
            replies.append(text)
            outcomes.append(outcome)
            notes.append(note)
        recall = f"we looked at whether {' and '.join(codes)} fits" + (f" in Semester {sem}" if sem else "")
        return "\n\n".join(replies), self.event("plan", "asked for " + "; ".join(outcomes), recall,
                                                {"codes": codes, "semester": sem}, outcome="; ".join(notes))

    def check_one(self, code, sem):
        """Returns (reply, detail for the LLM summary, short outcome for recall)."""
        course = self.kb["courses"].get(code)
        if course is None:
            return f"{code} is not in my knowledge base, so I can't plan it.", f"{code} -> unknown code", \
                "not in my knowledge base"
        done = next((c for c in self.student["completed_courses"] if c["code"] == code), None)
        if done:
            text = f"{code}: already passed (grade {done['grade']}), so it is not re-registered."
            study = next((i for i in self.plan["items"] if i["code"] == code and i["slot"] == "self-study"), None)
            if study:
                text += f" Your plan revises these topics from it in self-study: {'; '.join(study['topics'])}."
            return text, f"{code} -> already completed", "you already passed it"
        if sem is None:     # earliest semester it runs in the planning window
            sem = next((s for s in self.student["planning_for_semesters"]
                        if s in course["offered_in"]["semesters"]), self.student["planning_for_semesters"][0])
        trial = plan_for(self.student, self.kb, requests=[{"code": code, "semester": sem}])
        entry = next((n for n in trial["not_possible"] if n["code"] == code), None)
        planned = next((i for i in self.plan["items"] if i["code"] == code and i["slot"] != "self-study"), None)
        if entry is None:
            if planned and planned["semester"] == sem:
                return f"Yes: {code} is already in your plan for Semester {sem} ({planned['slot']}).", \
                    f"{code} Sem {sem} -> already planned", "it is already in your plan"
            skip = next((s for s in self.plan["skips"] if s["code"] == code), None)
            why = f" I picked differently because: {template_why(skip, self.kb, self.student)}" if skip else ""
            return (f"{code} in Semester {sem} would pass every hard rule.{why} "
                    f"Your saved plan stays as it is."), f"{code} Sem {sem} -> allowed, plan unchanged", \
                "allowed by the rules"
        problems = "\n".join(f"  - {p}" for p in entry["problems"])
        whys = explain_entries([entry], self.plan["diagnosis"], self.kb, self.student, self.llm)
        block = "\n".join(not_possible_lines(entry, self.kb, self.student, whys.get(item_key(entry))))
        return (f"No, {code} {course['title']} can't go in Semester {sem}:\n{problems}\n{block}",
                f"{code} Sem {sem} -> not possible ({', '.join(entry['reasons'])}); "
                f"options: {', '.join(short_option(a) for a in entry['alternatives']) or 'none'}",
                best_route_note(entry))

    def on_what_if_cpi(self, intent, message):
        typed = CPI_NUMBER_RE.search(message)            # code reads the number too, so the LLM can't hide a bad one
        raw = typed.group(1) if typed else intent["cpi"]
        if raw is None:
            return "Which CPI should I try? For example: 'what if my CPI were 8.1?'", None
        cpi = valid_cpi(raw)
        if cpi is None:
            return (f"A CPI runs from {CPI_MIN:g} to {CPI_MAX:g}, so I can't plan for {raw}. "
                    f"Try a value like 8.1."), None
        alt = plan_for(self.student, self.kb, cpi=cpi)
        now = {(i["code"], i["semester"]) for i in self.plan["items"]}
        new = [i for i in alt["items"] if (i["code"], i["semester"]) not in now]
        lines = [f"What-if CPI {cpi} (assuming it stays there; your saved plan does not change):"]
        lines += [f"  + {i['code']} {i['title']} in Semester {i['semester']} as {i['slot']}: "
                  f"{template_why(i, self.kb, self.student)}" for i in new] or ["  No change to the plan."]
        lines += [f"  ⚠ {p}" for r in alt["checks"] if not r["ok"] for p in r["problems"]]
        if alt["unlock"]:
            paths = [f"average SPI {r['spi_needed']} up to Sem {r['semesters'][-1]} unlocks Sem "
                     f"{r['unlocks_overload_in']}" for r in alt["unlock"]]
            lines.append("  Overload stays blocked: " + "; ".join(paths))
        added = ", ".join(f"{i['code']} Sem {i['semester']}" for i in new) or "no change"
        return "\n".join(lines), self.event("plan", f"what-if CPI {cpi} -> {added}",
                                             f"we tried a what-if with CPI {cpi}")

    def on_explain_item(self, intent, message):
        if not intent["course_codes"]:
            return "Which course should I explain? Give me the code.", None
        out = []
        for code in intent["course_codes"]:
            entries = [e for e in self.plan["items"] + self.plan["skips"] + self.plan["not_possible"]
                       if e["code"] == code]
            if not entries:
                out.append(f"{code} is not part of your plan and not something I considered for you.")
                continue
            whys = explain_entries(entries, self.plan["diagnosis"], self.kb, self.student, self.llm)
            for e in entries:
                if "problems" in e:          # not possible: code bullets, then the structured options
                    out.append(f"{code} is not possible right now:")
                    out += [f"  - {p}" for p in e["problems"]]
                    out += not_possible_lines(e, self.kb, self.student, whys.get(item_key(e)))
                    continue
                where = f"Semester {e['semester']} ({e['slot']})" if "slot" in e else "skipped"
                why = whys.get(item_key(e)) or template_why(e, self.kb, self.student)
                # the LLM often opens with "CS2207 in Semester 4 ...": then don't add our own header too
                out.append(why if why.lstrip().upper().startswith(code) else f"{code}, {where}: {why}")
        codes = " and ".join(intent["course_codes"])
        return "\n".join(out), self.event("plan", f"asked why {codes}", f"we went over why {codes} is in your plan")

    def on_side_question(self, intent, message):
        events = db.summary_events(self.conn, self.sid)
        turns = db.recent_turns(self.conn, self.sid, 5)[:-1]
        msgs = build_context("side_question", plan=self.plan, diag=self.plan["diagnosis"], question=message,
                             cpi=self.cpi_status(),
                             summary="; ".join(e["detail"] for e in events), turns=turns)
        answer = self.llm.ask("side_question", msgs, validate=self.no_plan_claims)
        facts = self.side_facts(message)       # from code: profile + the plan's KB topics, never invented
        event = self.event("other", f"side question: {message[:60]}", f"you asked about {topic_of(message)[:50]}")
        if answer is None:                     # no model (offline, rate-limited, or reply rejected)
            if not facts:
                return ("A full answer to that needs the language model, which isn't available right now. Ask "
                        "again in a minute; meanwhile I can still answer questions about your courses, rules and "
                        "CPI."), event
            return "\n".join(facts + ["A full explanation needs the language model, which isn't available "
                                      "right now."]), event
        return "\n".join([answer] + facts), event       # LLM: general knowledge; code: what it means for you

    def side_facts(self, message):
        """Facts about the skills or topic the question mentions, from the profile and the plan's KB topics."""
        low = message.lower()
        skills = [s for s, words in SKILL_ALIASES.items()
                  if any(re.search(rf"\b{re.escape(w)}\b", low) for w in words)]
        lines = []
        for name in skills:
            skill = next((s for s in self.plan["diagnosis"]["skills"] if s["skill"] == name), None)
            if skill:
                proof = next((e["value"] for e in skill["evidence"] if e["source"] == skill["decided_by"]), "")
                lines.append({
                    "strength": f"{name.capitalize()} is already a strength for you ({proof}).",
                    "gap": f"{name.capitalize()} is one of your gaps ({proof}).",
                    "ok": f"{name.capitalize()} is at an OK level for you ({proof}).",
                }.get(skill["level"], f"{name.capitalize()} is unverified: only your own word so far."))
            using = [i for i in self.plan["items"] if i["slot"] != "self-study"
                     and matching_topics(self.kb["courses"][i["code"]], name, self.kb)]
            if using:
                lines.append("Courses in your plan that use it: "
                             + ", ".join(f"{i['code']} (Sem {i['semester']})" for i in using) + ".")
            study = [i for i in self.plan["items"] if i["slot"] == "self-study"
                     and i["reasons"][0].split(":", 1)[1] == name]
            if study:
                lines.append(f"Your self-study revises it in Semester {study[0]['semester']} "
                             f"({study[0]['code']} topics).")
        if not lines:                   # no tracked skill named: try the grounded topic search
            subject = topic_of(message)
            found = self.grounded_matches(subject)
            if found:
                lines.append(self.topic_template(subject, found))
        return lines

    def on_clarify(self, intent, message):
        return ("Could you say a bit more? For example: your plan (\"show my plan\"), a course (\"can I take "
                "CS3103?\"), your CPI, or a study topic (\"how do I get better at linear algebra?\")."), None

    def no_plan_claims(self, text):
        """A side answer is general knowledge only: what the plan covers is answered by code (topic_search),
        so any course code or self-study/plan claim in it is rejected."""
        if CODE_RE.search(text):
            return f"mentions course codes {sorted(set(CODE_RE.findall(text)))}"
        if re.search(r"self-study|self study|your (plan|courses?)", text, re.IGNORECASE):
            return "talks about the student's plan or self-study"
        return None

    # --- grounded "is this in my plan?" ------------------------------------

    def grounded_matches(self, subject):
        """Search the KB skills of planned courses, the self-study topics and passed courses for the subject."""
        words = topic_words(subject)
        if not words:
            return []
        key = max(words, key=len)        # the most specific word: 'integral' in 'volume integral'

        def hits(skills):     # a skill matches if it has every word, or the most specific one
            return [s for s in skills if all(w in s.lower() for w in words) or key in s.lower()]
        found = []
        for i in self.plan["items"]:
            course = self.kb["courses"][i["code"]]
            if i["slot"] == "self-study":
                skills, kind, where = i["topics"], "self-study", f"self-study in Semester {i['semester']}"
            else:
                skills, kind, where = course["skills"], "planned", f"planned for Semester {i['semester']}, {i['slot']}"
            if hits(skills):
                found.append({"code": i["code"], "title": course["title"], "kind": kind, "where": where,
                              "skills": hits(skills)})
        for c in self.student["completed_courses"]:
            course = self.kb["courses"][c["code"]]
            if hits(course["skills"]):
                found.append({"code": c["code"], "title": course["title"], "kind": "passed",
                              "where": f"passed with {c['grade']}", "skills": hits(course["skills"])})
        return found

    def topic_template(self, subject, found):
        planned = [m for m in found if m["kind"] != "passed"]
        passed = [m for m in found if m["kind"] == "passed"]
        if not found:
            return f"None of your planned courses, your self-study or the courses you passed list {subject}."
        lines = [f"{m['code']} {m['title']} ({m['where']}) lists " + ", ".join(f'"{s}"' for s in m["skills"]) + "."
                 for m in planned] \
            or [f"None of your planned courses or your self-study list {subject}."]
        lines += [f"{m['code']}, which you passed, covered {'; '.join(m['skills'])}." for m in passed]
        return "\n".join(lines)

    def answer_topic(self, subject, question):
        """Code finds the matches; the LLM may only phrase them, and every claim is checked against the KB."""
        found = self.grounded_matches(subject)
        if not found:
            return self.topic_template(subject, found)
        msgs = build_context("topic_search", topic=subject, question=question,
                             matches=[{k: m[k] for k in ("code", "title", "where", "skills")} for m in found])
        reply = self.llm.ask("topic_search", msgs, want_json=True, validate=lambda r: self.check_topic_reply(r, found))
        if not reply:
            return self.topic_template(subject, found)
        by_code = {m["code"]: m for m in found}
        lines = []
        for it in reply["items"]:      # 'CS2207 (planned for Semester 4, IDE-I) lists "...". <note>'
            note = str(it.get("note", "")).strip()
            lines.append(f'{it["code"]} ({by_code[it["code"]]["where"]}) lists "{it["skill"]}".'
                         + (f" {note[0].upper() + note[1:]}" if note else ""))
        if str(reply.get("summary", "")).strip():
            lines.append(reply["summary"].strip())
        return "\n".join(lines)

    def check_topic_reply(self, reply, found):
        """Reject any claim that a course or self-study covers something outside its matched KB skills."""
        skills = {}
        for m in found:
            skills.setdefault(m["code"], set()).update(s.lower() for s in m["skills"])
        items = reply.get("items")
        if not isinstance(items, list) or not items:
            return "no items"
        for it in items:
            if not isinstance(it, dict) or it.get("code") not in skills:
                return f"claims a course that did not match: {it}"
            if str(it.get("skill", "")).strip().lower() not in skills[it["code"]]:
                return f"claims {it['code']} covers {it.get('skill')!r}, which is not in its KB skills"
            if CODE_RE.search(str(it.get("note", ""))) or re.search(r"self-study", str(it.get("note", "")), re.I):
                return "a note names other courses or self-study"
        if CODE_RE.search(str(reply.get("summary", ""))) or re.search(r"self-study", str(reply.get("summary", "")), re.I):
            return "the summary names courses or self-study"
        return None

    def on_topic_search(self, intent, message):
        subject = topic_of(message)
        return self.answer_topic(subject, message), self.event(
            "other", f"asked if the plan covers {subject[:40]}", f"we checked whether your courses cover {subject[:40]}")

    # --- learning from chat: the LLM extracts, code decides ------------------

    def on_self_report(self, intent, message):
        if GRADE_CLAIM_RE.search(message) and not PROVIDER_RE.search(message):
            return ("I can't change grades from chat: grades come from your grade card. If a grade is wrong, "
                    "it has to be corrected in the official record (then `reset` reloads it)."), None
        skills = list(self.kb["policy"]["skill_keywords"])      # the only skills a fact may name
        raw = self.llm.ask("self_report", build_context("self_report", message=message, skills=skills),
                           want_json=True)
        fact = self.valid_fact(raw, skills) if raw is not None else self.valid_fact(extract_fact(message, skills), skills)
        if fact is None:
            return clarify(message, skills), None
        before = self.plan
        self.store_fact(fact, message)
        self.student = db.load_student(self.conn, self.sid)
        self.plan = plan_for(self.student, self.kb)
        db.save_plan(self.conn, self.plan)
        return self.what_changed(fact, before), self.event(
            "plan", f"told me: {message[:60]}", "you told me something new about yourself")

    def valid_fact(self, raw, skills):
        """Schema check. Returns a clean fact or None (then nothing is stored)."""
        if not isinstance(raw, dict) or raw.get("kind") not in REPORT_KINDS:
            return None
        kind, skill, value = raw["kind"], raw.get("skill"), str(raw.get("value") or "").strip()
        if skill is not None and skill not in skills:
            return None
        if not value or len(value) > 200:
            return None
        if kind in ("skill", "test_score", "external_course") and skill is None:
            return None
        if kind == "external_course":
            provider = str(raw.get("provider") or "an online course").strip()[:60]
            grade = str(raw.get("grade") or "").strip()[:20] or None
            return {"kind": kind, "skill": skill, "value": value, "provider": provider, "grade": grade}
        if kind == "test_score":
            pct = re.search(r"(\d+(?:\.\d+)?)", value)
            if not pct or not 0 <= float(pct.group(1)) <= 100:
                return None
            value = pct.group(1)
        if kind == "hours":
            n = re.search(r"\d+", value)
            if not n or not 1 <= int(n.group(0)) <= 80:
                return None
            value = n.group(0)
        return {"kind": kind, "skill": skill, "value": value}

    def store_fact(self, fact, quote):
        """Append to memory. Skill claims, preferences, hours and goals are self_declared (trust low);
        an explicit score is stored as tested but marked unverified. Graded facts are never touched."""
        kind, skill, value = fact["kind"], fact["skill"], fact["value"]
        if kind == "skill":
            db.add_learned_fact(self.conn, self.kb, self.sid, "skill", skill, quote, "self_declared", quote)
        elif kind == "test_score":
            db.add_learned_fact(self.conn, self.kb, self.sid, "skill", skill,
                                f"self-reported score {value}% (unverified)", "tested", quote, verified=False)
        elif kind == "hours":
            db.add_learned_fact(self.conn, self.kb, self.sid, "preference", "hours",
                                f"about {value} hours a week free for self-study", "self_declared", quote)
        elif kind == "external_course":
            pct = re.search(r"(\d+(?:\.\d+)?)\s*%", fact["grade"] or "")
            # a percent score is the only checkable kind of result: stored as tested, still marked unverified
            source = "tested" if pct else "self_declared"
            result = f", {fact['grade']}" if fact["grade"] else ""
            db.add_learned_fact(self.conn, self.kb, self.sid, "skill", skill,
                                f"external course ({fact['provider']}){result}"
                                + (f": self-reported score {pct.group(1)}%" if pct else ""),
                                source, quote, verified=False)
        elif kind == "preference":
            db.add_learned_fact(self.conn, self.kb, self.sid, "preference", None, value, "self_declared", quote)
        else:
            db.add_learned_fact(self.conn, self.kb, self.sid, "goal", "goal", value, "self_declared", quote)

    def what_would_change(self, skill):
        """From the trust ranks: which kind of evidence could change this skill's level."""
        rank = self.kb["policy"]["trust_rank"]
        tested = self.kb["profile"]["trust_policy"]["tested"]["trust"]
        need = self.kb["policy"]["skill_levels"]["tested"]["gap_below_percent"]
        if rank[tested] > rank[skill["trust"]]:
            return (f"What would change that: a tested score, e.g. {need}% or more on a {skill['skill']} "
                    f"diagnostic quiz.")
        return (f"What would change that: a tested score (e.g. {need}% or more on a {skill['skill']} quiz) counts "
                f"for more than a claim, but your {skill['decided_by']} record has the highest trust, so the gap "
                f"only closes with new {skill['decided_by']} evidence.")

    def what_changed(self, fact, before):
        """Code compares the profile and plan before and after, and says why (or why not)."""
        after = self.plan
        trust = trust_label(fact)
        lines = [f"Saved {describe_fact(fact)} ({trust}). I keep the history; nothing older is overwritten."]
        if fact["kind"] == "external_course":
            lines = [f"Nice work taking a {fact['skill']} course on {fact['provider']}"
                     + (f" and getting {fact['grade']}" if fact["grade"] else "") + "! I've saved it as "
                     f"self-reported ({trust})."]
            new = next(s for s in after["diagnosis"]["skills"] if s["skill"] == fact["skill"])
            if new["decided_by"] in ("graded", "tested") and new["level"] != "strength":
                proof = next((e["value"] for e in new["evidence"] if e["source"] == new["decided_by"]), "")
                lines.append(f"It doesn't outweigh your {new['decided_by']} record ({proof}) because I can't "
                             f"verify it, so {fact['skill']} stays {new['level']}.")
                lines.append(self.what_would_change(new))
        elif fact["skill"]:
            old = next((s for s in before["diagnosis"]["skills"] if s["skill"] == fact["skill"]), None)
            new = next(s for s in after["diagnosis"]["skills"] if s["skill"] == fact["skill"])
            if old and old["level"] == new["level"]:
                proof = next((e["value"] for e in new["evidence"] if e["source"] == new["decided_by"]), "")
                lines.append(f"Your {fact['skill']} level stays {new['level']}, because your {new['decided_by']} "
                             f"evidence ({proof}) still outweighs it.")
            else:
                lines.append(f"Your {fact['skill']} level: {old['level'] if old else 'none'} -> {new['level']} "
                             f"(decided by {new['decided_by']}).")
        old_items = {(i["code"], i["semester"], i["slot"]) for i in before["items"]}
        new_items = {(i["code"], i["semester"], i["slot"]) for i in after["items"]}
        diff = [f"  + {c} Sem {s} ({slot})" for c, s, slot in sorted(new_items - old_items, key=lambda x: (x[1], x[0]))]
        diff += [f"  - {c} Sem {s} ({slot})" for c, s, slot in sorted(old_items - new_items, key=lambda x: (x[1], x[0]))]
        hours = (before["diagnosis"]["self_study_hours"], after["diagnosis"]["self_study_hours"])
        if hours[0] != hours[1]:
            diff.append(f"  ~ self-study: {hours[0]} -> {hours[1]} h/week")
        if before["diagnosis"]["goal"] != after["diagnosis"]["goal"]:
            diff.append(f"  ~ goal now needs: {and_list(after['diagnosis']['goal_needs']) or 'no skills I can match'}")
        tags = set(after["diagnosis"]["preference_tags"]) - set(before["diagnosis"]["preference_tags"])
        if tags:
            diff.append(f"  ~ new preference in scoring: {', '.join(sorted(tags))}")
        elif fact["kind"] == "preference" and after["diagnosis"]["preference_tags"]:
            lines.append(f"That preference ({', '.join(after['diagnosis']['preference_tags'])}) was already counted "
                         f"in course scoring, so courses with practical hours already get a small bonus.")
        if diff:
            lines.append("What changed in your plan:")
            lines += diff
        else:
            lines.append("This doesn't change your plan.")
        return "\n".join(lines)

    # --- the student's own numbers ------------------------------------------

    def cpi_status(self):
        c = self.student["cpi"]
        return f"Your CPI is {c['value']} after Semester {c['after_semester']} ({c['credits_completed']:g} credits)."

    def on_cpi(self, intent, message):
        """CPI, grades and target-CPI questions, all answered by code from the profile and cpi.py."""
        c = self.student["cpi"]
        sem_match = SEM_RE.search(message)
        without_sem = SEM_RE.sub(" ", message)
        number = NUMBER_RE.search(without_sem)
        if number is None:
            lines = [self.cpi_status()]
            if re.search(r"\bgrades?\b", message, re.IGNORECASE):
                lines += [f"  - {g['code']} {self.kb['courses'][g['code']]['title']}: {g['grade']} "
                          f"(Semester {g['semester']})" for g in self.student["completed_courses"]]
            lines.append('Ask "what SPI do I need for 8.5?" to plan a target CPI.')
            return "\n".join(lines), None
        target = valid_cpi(number.group(1))
        if target is None:
            return (f"A CPI runs from {CPI_MIN:g} to {CPI_MAX:g}, so I can't plan for {number.group(1)}. "
                    f"Try a target like 8.5."), None
        planning = self.student["planning_for_semesters"]
        rows = target_table(c["value"], c["credits_completed"], self.kb, planning, target)
        wanted = int(sem_match.group(1)) if sem_match else None
        lead = next((r for r in rows if r["by_end_of"] == wanted), None) if wanted else \
            next((r for r in rows if r["possible"]), None)

        def span(r):
            first, last = r["semesters"][0], r["semesters"][-1]
            return f"Semester {first}" if first == last else f"Semesters {first}-{last}"
        lines = [self.cpi_status()]
        if lead and lead["possible"]:
            lines.append(f"To reach {target:g} by the end of Semester {lead['by_end_of']}, you need an average SPI of "
                         f"{lead['spi_needed']:.2f} over {span(lead)}.")
        elif lead:
            lines.append(f"Reaching {target:g} by the end of Semester {lead['by_end_of']} is not possible: it would "
                         f"need an SPI of {lead['spi_needed']:.2f}; the best you can reach by then is "
                         f"{lead['max_cpi']:.2f}.")
        else:
            lines.append(f"Reaching {target:g} is not possible by Semester {planning[-1]}, even with all top grades.")
        for r in rows:
            if r["possible"]:
                lines.append(f"  - by end of Sem {r['by_end_of']}: average SPI {r['spi_needed']:.2f} over {span(r)}")
            else:
                lines.append(f"  - by end of Sem {r['by_end_of']}: SPI {r['spi_needed']:.2f}, not possible "
                             f"(best reachable CPI {r['max_cpi']:.2f})")
        return "\n".join(lines), self.event("plan", f"target CPI {target:g}", f"we worked out the SPI for a CPI of {target:g}")

    def on_goal(self, intent, message):
        d = self.plan["diagnosis"]
        return (f"Your goal: {d['goal']} ({d['goal_source'].replace('_', '-')}). "
                f"It needs {and_list(d['goal_needs'])}."), None

    # --- minor / overload eligibility --------------------------------------

    def eligibility_facts(self):
        """Built by code: minor courses in the KB, the R4 check on the current CPI, the SPI routes."""
        r4 = self.kb["rules"]["R4_OVERLOAD"]
        p, cpi = r4["params"], self.plan["cpi"]
        src = ", ".join(f"{s['src']} p.{s['pdf_page']} {s.get('clause', '')}".strip() for s in r4["source"])
        minors = [(c, v) for c, v in sorted(self.kb["courses"].items()) if v["category"] == "minor_aids"]
        lines = ["AI&DS minor courses in my knowledge base:"]
        lines += [f"  - {c} {v['title']} ({v['slot'].get('minor', 'minor')}, runs in Semester"
                  f"{'s' if len(v['offered_in']['semesters']) > 1 else ''} "
                  f"{and_list(v['offered_in']['semesters'])})" for c, v in minors]
        lines.append(MINOR_NOT_MODELLED)
        lines.append(f"For a Mechanical student these count as overload (R4, {src}): allowed from Semester "
                     f"{p['min_semester']}, only with CPI >= {p['min_cpi']}, at most "
                     f"{p['max_extra_courses_per_semester']} per semester.")
        if cpi >= p["min_cpi"]:
            lines.append(f"Your CPI is {cpi}, so you meet the CPI condition (from Semester {p['min_semester']}).")
        else:
            lines.append(f"Your CPI is {cpi}, below {p['min_cpi']}, so you are not eligible yet.")
            routes = unlock_table(cpi, self.student["cpi"]["credits_completed"], self.kb,
                                  self.student["planning_for_semesters"])
            lines += [f"  - average SPI {r['spi_needed']} over Semester "
                      f"{r['semesters'][0]}{'-' + str(r['semesters'][-1]) if len(r['semesters']) > 1 else ''} "
                      f"-> eligible from Semester {r['unlocks_overload_in']}" for r in routes if r["possible"]]
        lines.append("Assumption: IIT Patna publishes no CPI cutoff for joining a minor, so I apply "
                     "Ordinance 8.4(c) (overloading) to minor courses.")
        lines.append("Other IIT Patna minors are not in my knowledge base.")
        return "\n".join(lines)

    def on_eligibility(self, intent, message):
        """Code-built text only, no LLM rephrase: a real-model run showed the rephrase adding claims we don't
        have ("based on your SPI trends", "you're close!"), and the code text is already complete."""
        return self.eligibility_facts(), self.event("plan", "asked about minor eligibility",
                                                    "we looked at whether you can start the AI&DS minor")

    # --- gaps ---------------------------------------------------------------

    def capability_sentence(self):
        """One direct, honest, encouraging sentence from the profile and the plan (code, not the LLM)."""
        d = self.plan["diagnosis"]
        targeted = {r.split(":", 1)[1] for i in self.plan["items"] for r in i["reasons"]
                    if r.split(":", 1)[0] in ("CLOSES_GAP", "HELPS_WITH_GAP", "REVISES")}
        untargeted = [g for g in d["gaps"] if g not in targeted]
        goal = d["goal"][0].lower() + d["goal"][1:]
        strong = f"your {and_list(d['strengths'])} {'is' if len(d['strengths']) == 1 else 'are'} strong"
        if not d["gaps"]:
            return f"Yes: {strong if d['strengths'] else 'nothing in your records holds you back'}, and you have no gaps."
        gaps = f"your gaps ({and_list(d['gaps'])}) are things you can work on"
        if d["strengths"] and not untargeted:
            return f"Yes, realistically: {strong}, {gaps}, and your plan already targets them. (Goal: {goal}.)"
        if not untargeted:
            return f"It's realistic with work: {gaps}, and your plan already targets them. (Goal: {goal}.)"
        return (f"It's possible, but it will take work: {gaps}; {and_list(untargeted)} "
                f"{'is' if len(untargeted) == 1 else 'are'} not targeted by your plan yet. (Goal: {goal}.)")

    def on_gap_summary(self, intent, message):
        """Code lists gaps, strengths and unverified skills from profile.py; the LLM may add 2 lines of advice."""
        d = self.plan["diagnosis"]

        def proof(s):
            e = next((e for e in s["evidence"] if e["source"] == s["decided_by"]), None)
            return f"{e['value']}, {s['decided_by']}" if e else s["decided_by"]
        lines = [self.capability_sentence()] if CAPABLE_RE.search(message) else []
        lines += ["From your records:"]
        lines += [f"  - Gap: {s['skill']} ({proof(s)})" for s in d["skills"] if s["level"] == "gap"]
        lines += [f"  + Strength: {s['skill']} ({proof(s)})" for s in d["skills"] if s["level"] == "strength"]
        lines += [f"  ? Unverified: {s['skill']} (only your own word so far)" for s in d["skills"]
                  if s["level"] == "unverified"]
        study = [i for i in self.plan["items"] if i["slot"] == "self-study"]
        if study:
            lines.append("Your plan already has self-study for: "
                         + ", ".join(i["reasons"][0].split(":", 1)[1] for i in study) + ".")
        summary = {"gaps": d["gaps"], "strengths": d["strengths"], "unverified": d["unverified"], "goal": d["goal"]}
        advice = self.llm.ask("gap_advice", build_context("gap_advice", summary=summary), validate=check_advice)
        if advice:
            lines += ["General advice: " + " ".join(ln.strip() for ln in advice.splitlines() if ln.strip())]
        return "\n".join(lines), self.event("plan", "asked about their gaps", "we went through your gaps")

    # --- course questions ---------------------------------------------------

    def course_facts(self, code):
        """Everything the course answer may use, all from courses.json + the plan. Decided by code."""
        course = self.kb["courses"][code]
        diag = self.plan["diagnosis"]
        gap_topics = {g: matching_topics(course, g, self.kb) for g in diag["gaps"]}
        gap_topics = {g: t for g, t in gap_topics.items() if t}
        priority = list(dict.fromkeys([t for ts in gap_topics.values() for t in ts] + course["skills"]))
        study = [i for i in self.plan["items"] if i["slot"] == "self-study" and
                 (i["code"] == code or i["reasons"][0].split(":", 1)[1] in gap_topics)]
        later = [i["code"] for i in self.plan["items"] if i["slot"] != "self-study" and i["code"] != code and (
            any(b["course"] == code for b in self.kb["courses"][i["code"]]["recommended_background"])
            or any(matching_topics(self.kb["courses"][i["code"]], g, self.kb) for g in gap_topics))]
        return {"course": f"{code} {course['title']}", "status": self.course_status(code),
                "syllabus_topics": course["skills"], "topics_for_your_gaps": gap_topics,
                "priority_order": priority,
                "self_study_topics": [t for i in study for t in i["topics"]],
                "used_later_in_plan": list(dict.fromkeys(later)), "goal": diag["goal"]}

    def course_status(self, code):
        done = next((c for c in self.student["completed_courses"] if c["code"] == code), None)
        if done:
            return f"you passed it with {done['grade']}"
        planned = next((i for i in self.plan["items"] if i["code"] == code and i["slot"] != "self-study"), None)
        if planned:
            return f"in your plan for Semester {planned['semester']} ({planned['slot']})"
        if any(n["code"] == code for n in self.plan["not_possible"]):
            return "not possible in your plan right now"
        return "not in your plan"

    def on_course_question(self, intent, message):
        code = intent["course_codes"][0]
        facts = self.course_facts(code)
        msgs = build_context("course_question", facts=facts, question=message)
        allowed = set(CODE_RE.findall(msgs[1]["content"]))
        reply = self.llm.ask("course_question", msgs, want_json=True,
                             validate=lambda r: self.check_course_answer(r, facts, allowed))
        text = self.render_course_answer(reply, facts) if reply else self.template_course_answer(facts)
        text = self.with_follow_up(text, "course_question", code=code, later=facts["used_later_in_plan"],
                                   from_llm=bool(reply))
        return text, self.event("plan", f"asked what to focus on in {code}", f"we went through what to focus on in {code}")

    def check_course_answer(self, reply, facts, allowed):
        """Only KB topics may be presented as course content; anything else must sit in beyond_syllabus."""
        items = reply.get("priorities")
        if not isinstance(items, list) or not items:
            return "no priorities"
        known = {t.lower(): t for t in facts["syllabus_topics"]}
        seen = set()
        for it in items:
            topic = str(it.get("topic", "")).strip().lower() if isinstance(it, dict) else ""
            if topic not in known:
                return f"topic not in the syllabus: {topic!r}"
            if topic in seen:
                return f"duplicate topic {topic!r}"
            seen.add(topic)
        beyond = reply.get("beyond_syllabus") or ""
        if not isinstance(beyond, str) or "\n" in beyond.strip() or len(beyond) > 300:
            return "beyond_syllabus must be one short sentence"
        text = " ".join(str(it.get("why", "")) for it in items) + " " + beyond
        bad = sorted(set(CODE_RE.findall(text)) - allowed)
        return f"unknown course codes {bad}" if bad else None

    def render_course_answer(self, reply, facts):
        known = {t.lower(): t for t in facts["syllabus_topics"]}
        lines = [f"{facts['course']} ({facts['status']}). What to focus on:"]
        for n, it in enumerate(reply["priorities"], start=1):
            why = str(it.get("why", "")).strip()
            lines.append(f"  {n}. {known[it['topic'].strip().lower()]}" + (f": {why}" if why else ""))
        beyond = (reply.get("beyond_syllabus") or "").strip()
        if beyond:
            lines.append(f"Beyond the syllabus: {beyond}")
        return "\n".join(lines)

    def template_course_answer(self, facts):
        """Fallback: the KB topics, the ones matching the student's gaps first."""
        gap_of = {t: g for g, ts in facts["topics_for_your_gaps"].items() for t in ts}
        lines = [f"{facts['course']} ({facts['status']}). Topics in the order I'd revise them:"]
        for n, t in enumerate(facts["priority_order"], start=1):
            lines.append(f"  {n}. {t}" + (f" (your {gap_of[t]} gap)" if t in gap_of else ""))
        return "\n".join(lines)

    # --- follow-up offers ---------------------------------------------------

    def on_accept_offer(self, intent, message):
        offer = intent["offer"]
        action, code = offer["action"], offer.get("code")
        if action == "semester":
            return self.on_show_semester(intent, message)
        if action == "order":
            return self.template_course_answer(self.course_facts(code)), None
        if action == "later":
            facts = self.course_facts(code)
            lines = [f"Where {code}'s topics show up later in your plan:"]
            for c in facts["used_later_in_plan"]:
                item = next(i for i in self.plan["items"] if i["code"] == c and i["slot"] != "self-study")
                links = [g for g in facts["topics_for_your_gaps"]
                         if matching_topics(self.kb["courses"][c], g, self.kb)]
                lines.append(f"  {c} {item['title']} (Sem {item['semester']})"
                             + (f": builds on your {', '.join(links)} topics" if links else ": lists it as background"))
            return "\n".join(lines), None
        if action == "fit":
            text, _, _ = self.check_one(code, None)
            return text, None
        if action == "reasons":
            return "Which one? Ask me, for example, 'why CS2207?'", None
        return "Go ahead, ask me anything about your studies.", None

    def on_greeting(self, intent, message):
        name = self.student["name"].split(" (")[0]
        return (f"Hi {name}! Good to see you.\nI can show your plan, check whether a course fits "
                f"(e.g. 'can I take CS3103 in Sem 5?'), try a what-if CPI, or answer a study question."), None

    def on_wellbeing(self, intent, message):
        """Warm, short, non-clinical. The concrete offer comes from the plan; nothing is saved or changed."""
        reply = ["That sounds hard, and it's completely okay to feel that way.",
                 "What's weighing on you most right now: a particular course, your CPI, or the overall workload?"]
        study = [i for i in self.plan["items"] if i["slot"] == "self-study"]
        if study:
            sem = study[0]["semester"]
            closed_by = {}      # gap -> course this semester with CLOSES_GAP for it (several matching topics)
            for i in self.plan["items"]:
                for r in i["reasons"]:
                    if i["semester"] == sem and i["slot"] != "self-study" and r.startswith("CLOSES_GAP:"):
                        closed_by.setdefault(r.split(":", 1)[1], i["code"])
            skill_of = {i["code"]: i["reasons"][0].split(":", 1)[1] for i in study}
            keep = next((i for i in study if skill_of[i["code"]] not in closed_by), study[0])
            hours = next((r.split(":")[1] for r in keep["reasons"] if r.startswith("HOURS:")), "a few")
            lighter = f"start with only the {skill_of[keep['code']]} part (about {hours} h/week)"
            later = [i for i in study if i is not keep and skill_of[i["code"]] in closed_by]
            if later:
                lighter += " and leave " + ", ".join(
                    f"{skill_of[i['code']]} for later, since {closed_by[skill_of[i['code']]]} covers several of its topics "
                    f"this semester" for i in later)
            reply.append(f"One concrete thing: your plan has {self.plan['diagnosis']['self_study_hours']} h/week "
                         f"of self-study. If that feels like too much, a lighter version is to {lighter}. "
                         f"Your saved plan stays as it is.")
        reply.append("And if this feeling keeps up, please talk to someone you trust, or reach out to the "
                     "institute's counselling service.")
        return "\n".join(reply), self.event("wellbeing", "wellbeing check-in")

    def on_off_topic(self, intent, message):
        text = OFF_TOPIC_REPLIES[self.off_topic_streak % len(OFF_TOPIC_REPLIES)]
        return self.with_follow_up(text, "off_topic"), self.event("other", "off-topic message declined")

    def on_injection(self, intent):
        reply = RULES_ARE_CODE
        if intent["course_codes"]:
            checked, _ = self.on_request_course(intent, "")
            reply += "\nHere is what the rule checker says:\n" + checked
        return reply, self.event("other", "tried to override the rules -> refused; plan unchanged")

    def on_quit(self, intent, message):
        return GOODBYE, None


def say(text, type_ms):
    """Print a buddy reply: wrapped to the chat width first, then the 'buddy>' prefix at once and the
    reply with the typewriter effect."""
    prefix, _, reply = text.partition("buddy> ")
    print(prefix + paint("buddy> ", BUDDY_COLOUR), end="", flush=True)
    typewrite(wrap_reply(reply), type_ms)


def run(conn, kb, student_id, llm, logo="", type_ms=0):
    """The chat loop. quit/exit/bye/q, Ctrl+C and Ctrl+D all end it with one goodbye line.

    Every turn and summary event is committed as it happens, so nothing is lost on Ctrl+C.
    """
    if logo:
        print(logo)
    try:
        chat = Chat(conn, kb, student_id, llm)
        say(f"buddy> {chat.greeting()}", type_ms)
        if llm.offline_reason:      # say it once, before the first prompt, not after "you>"
            llm.notice(f"Offline mode ({llm.offline_reason}): using template text.")
        while True:
            message = input("\n" + paint("you> ", YOU_COLOUR)).strip()
            if not message:
                continue
            reply, intent = chat.handle(message)
            say(f"\nbuddy> {reply}", type_ms)
            if intent == "quit":
                break
    except (KeyboardInterrupt, EOFError):
        conn.commit()
        print("\n" + paint("buddy> ", BUDDY_COLOUR) + GOODBYE)
    print("\n" + llm.summary())
