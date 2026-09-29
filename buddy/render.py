"""Terminal output. Formatting only: no decisions are made here."""
import os
import sys

from buddy.explain import conflict_notice, item_key, template_why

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


def startup_logo(no_logo, stream=sys.stdout):
    """Logo for the start of chat, or '' with --no-logo or when output is not a terminal (tests, logs).

    Colour only on a terminal and only if NO_COLOR is not set (https://no-color.org).
    """
    if no_logo or not stream.isatty():
        return ""
    return LOGO if os.environ.get("NO_COLOR") else f"{GREEN}{LOGO}{RESET}"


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
        extra = why(n, keys=("reasons", "alternatives"))
        if extra:
            lines.append(f"      {extra}")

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
