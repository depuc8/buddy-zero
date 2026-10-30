"""Terminal output. Formatting only: no decisions are made here."""
import os
import re
import shutil
import sys
import textwrap
import time

from buddy.explain import conflict_notice, item_key, not_possible_lines, template_why

MARK = {"hard": "✘", "soft": "⚠", "info": "ℹ"}

LOGO = r"""
      _______
     /\  ◆  /\        ___         _    _           ____
    /__\___/__\      | _ )_  _ __| |__| |_  _     |_  /___ _ _ ___
       (o o)         | _ \ || / _` / _` | || |     / // -_) '_/ _ \
       ( ▿ )         |___/\_,_\__,_\__,_|\_, |    /___\___|_| \___/
       /|_|\                             |__/
    learning buddy · IIT Patna
"""[1:]     # [1:] drops the newline after the opening quotes
GREEN, RESET = "\033[32m", "\033[0m"
BUDDY_COLOUR = GREEN                    # the "buddy>" prompt
YOU_COLOUR = "\033[38;2;206;226;145m"   # the "you>" prompt: #CEE291 as a 24-bit terminal colour

WRAP_WIDTH = 80      # chat replies are wrapped to min(terminal width, WRAP_WIDTH) columns
LIST_ITEM_RE = re.compile(r"^(\s*(?:\d+\.|-|\+|\?|✔|✘|⚠)\s+)")    # "  1. ", "  - ", "  ✔ " ...
TYPE_MS = 8          # typewriter speed in chat: ms per character (env BUDDY_TYPE_MS overrides, 0 = off)
PAUSE_MS = 90        # extra pause after . ? ! (end of sentence) and after a newline


def startup_logo(no_logo, stream=None):
    """Logo for the start of chat, or '' with --no-logo or when output is not a terminal (tests, logs).

    Colour only on a terminal and only if NO_COLOR is not set (https://no-color.org).
    """
    stream = stream or sys.stdout         # looked up now, not at import (tests swap sys.stdout)
    if no_logo or not stream.isatty():
        return ""
    return paint(LOGO, GREEN, stream)


def colour_on(stream=None):
    """Colour only on a real terminal, and never when NO_COLOR is set (https://no-color.org)."""
    stream = stream or sys.stdout
    return stream.isatty() and not os.environ.get("NO_COLOR")


def paint(text, colour, stream=None):
    return f"{colour}{text}{RESET}" if colour_on(stream) else text


def wrap_width():
    return min(shutil.get_terminal_size((WRAP_WIDTH, 24)).columns, WRAP_WIDTH)


def hyphenate_long_words(line, room):
    """Only a word longer than the line is split, with a plain hyphen at each break."""
    out = []
    for word in line.split(" "):
        while len(word) > room:
            out.append(word[:room - 1] + "-")
            word = word[room - 1:]
        out.append(word)
    return " ".join(out)


def wrap_reply(text, prefix="buddy> ", width=None):
    """Wrap a reply at word boundaries. Continuation lines start under the text after the prefix;
    a list item's continuation lines also line up under the item's text."""
    width = width or wrap_width()
    pad = " " * len(prefix)
    room = width - len(pad)
    out = []
    for line in text.splitlines() or [""]:
        marker = LIST_ITEM_RE.match(line)
        lead = marker.group(1) if marker else re.match(r"\s*", line).group(0)
        hang = " " * len(lead)
        line = hyphenate_long_words(line, room - len(hang))
        out += textwrap.wrap(line, width=room, subsequent_indent=hang, break_long_words=False,
                             break_on_hyphens=False, drop_whitespace=True) or [""]
    return f"\n{pad}".join(out)


def type_delay_ms(no_typing, stream=None):
    """Typewriter speed for chat replies; 0 (print at once) with --no-typing or when not a terminal."""
    stream = stream or sys.stdout
    if no_typing or not stream.isatty():
        return 0
    try:
        return max(0.0, float(os.environ.get("BUDDY_TYPE_MS", TYPE_MS)))
    except ValueError:
        return TYPE_MS


def typewrite(text, ms, stream=None, sleep=time.sleep):
    """Print an already-validated reply character by character, then a newline.

    Ctrl+C while typing prints the rest at once instead of exiting; Ctrl+C at the prompt still exits.
    """
    stream = stream or sys.stdout
    if ms <= 0:
        stream.write(text + "\n")
        stream.flush()
        return
    done = 0
    try:
        for done, ch in enumerate(text, start=1):
            stream.write(ch)
            stream.flush()
            end_of_sentence = ch in ".?!" and text[done:done + 1] in ("", " ", "\n")   # not "8.62"
            sleep((ms + (PAUSE_MS if end_of_sentence or ch == "\n" else 0)) / 1000)
    except KeyboardInterrupt:
        stream.write(text[done:])
    stream.write("\n")
    stream.flush()


def term(sem):
    return "Autumn" if sem % 2 else "Spring"


def render_profile(plan, student):
    d = plan["diagnosis"]
    cpi = student["cpi"]
    lines = [
        f"Buddy Zero: plan for {student['id']} {student['name']}, {student['programme']} {student['department']}",
        f"CPI {cpi['value']} after Semester {cpi['after_semester']} ({cpi['source']}, trust {cpi['trust']}), "
        f"{cpi['credits_completed']} credits done, planning Semesters "
        f"{student['planning_for_semesters'][0]}-{student['planning_for_semesters'][-1]}",
    ]
    if plan["what_if"]:
        lines.append(f"WHAT-IF: planning as if CPI were {plan['cpi']} (and stays there). Not saved.")
    lines += ["", "PROFILE (the highest-trust evidence decides)",
              f"  {'skill':46} {'level':11} {'decided by':22} status"]
    for s in d["skills"]:
        lines.append(f"  {s['skill']:46} {s['level']:11} {s['decided_by'] + ' (' + s['trust'] + ')':22} {s['status']}")
    lines.append(f"  Goal: {d['goal']} ({d['goal_source']}); needs: {', '.join(d['goal_needs'])}")
    for s in d["conflicts"]:
        lines.append(f"  Note on {s['skill']}: {conflict_notice(s)}")
    lines.append(f"  Gaps: {', '.join(d['gaps']) or 'none'} | Strengths: {', '.join(d['strengths']) or 'none'}"
                 f" | Unverified (not used to skip anything): {', '.join(d['unverified']) or 'none'}")
    return lines


def render_plan(plan, student, kb, whys=None):
    """whys: {item_key: text} from the LLM; anything missing uses the template."""
    whys = whys or {}

    def why(entry, keys=("reasons",)):
        return whys.get(item_key(entry)) or template_why(entry, kb, student, keys)

    lines = render_profile(plan, student) + ["", "PLAN"]
    for sem in student["planning_for_semesters"]:
        lines.append(f"Semester {sem} ({term(sem)}), {plan['credits'][str(sem)]} credits in total")
        sem_items = [i for i in plan["items"] if i["semester"] == sem and i["slot"] != "self-study"]
        if not any(i["slot"] != "core" for i in sem_items):
            lines.append("  (only core courses this semester; no IDE slot or overload)")
        for i in sem_items:
            lines.append(f"  {i['code']}  {i['title']}  [{i['slot']}]  {i['credits']} cr")
            lines.append(f"      why: {why(i)}")
            lines.append(f"      reasons: {', '.join(i['reasons'])} | sources: {', '.join(i['sources'])}")

    lines += ["", "SKIPPED"]
    for s in plan["skips"]:
        lines.append(f"  {s['code']}  {s['title']}: {why(s)}")

    study = [i for i in plan["items"] if i["slot"] == "self-study"]
    if study:
        lines += ["", "SELF-STUDY (no credit, not registered)"]
    for i in study:
        skill = i["reasons"][0].split(":", 1)[1]
        hours = next((r.split(":")[1] for r in i["reasons"] if r.startswith("HOURS:")), None)
        lines.append(f"  Self-study, Semester {i['semester']}: revise {i['code']} topics for {skill}"
                     + (f" (about {hours} h/week)" if hours else ""))
        lines += [f"      - {t}" for t in i["topics"]]
        lines.append(f"      why: {why(i)}")
        lines.append(f"      reasons: {', '.join(i['reasons'])} | sources: {', '.join(i['sources'])}")

    if plan["not_possible"]:
        lines += ["", "NOT POSSIBLE"]
    for n in plan["not_possible"]:
        head = f"in Semester {n['semester']} (your request)" if n.get("requested") else ""
        lines.append(f"  ✘ {n['code']} {n.get('title', '')} {head}".rstrip())
        for p in n["problems"]:
            lines.append(f"      - {p}")
        lines += [f"      {line}" for line in not_possible_lines(n, kb, student, whys.get(item_key(n)))]

    if plan["unlock"]:
        r4 = kb["rules"]["R4_OVERLOAD"]["params"]
        lines += ["", f"CPI PATH: SPI needed to reach CPI {r4['min_cpi']} and unlock overload (R4)"]
        for row in plan["unlock"]:
            first, last = row["semesters"][0], row["semesters"][-1]
            sems = str(first) if first == last else f"{first}-{last}"
            ok = "" if row["possible"] else "  (not reachable: above the top grade point)"
            lines.append(f"  average SPI {row['spi_needed']:.2f} over Semester {sems} ({row['credits']} credits)"
                         f" -> overload possible from Semester {row['unlocks_overload_in']}{ok}")

    if plan["warnings"]:
        lines += ["", "WARNINGS (soft)"] + [f"  ⚠ {w}" for w in plan["warnings"]]

    lines += ["", "RULE CHECKS"]
    for r in plan["checks"]:
        mark = "✔" if r["ok"] else MARK[r["kind"]]
        note = ": not applicable, no online-credit items" if r["ok"] and r["kind"] == "info" else ""
        lines.append(f"  {mark} {r['id']} ({r['kind']}){note}")
        lines += [f"      {p}" for p in r["problems"]]
    return "\n".join(lines)
