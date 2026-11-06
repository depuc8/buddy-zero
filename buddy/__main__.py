"""CLI entry point: python -m buddy <command>."""
import argparse
import sys

try:    # importing litellm takes ~2 s; Ctrl+C during it should not print a traceback
    from dotenv import load_dotenv

    from buddy import chat, db
    from buddy.cpi import CPI_MAX, CPI_MIN, valid_cpi
    from buddy.explain import llm_whys
    from buddy.kb import KBError, load_kb
    from buddy.llm import LLM
    from buddy.planner import plan_for
    from buddy.render import render_plan, startup_logo, type_delay_ms
    from buddy.rules import failed_ids, hard_ok
except KeyboardInterrupt:
    sys.exit("\nStopped.")


def cpi_arg(text):
    """argparse type for --cpi: a real number from 0 to 10."""
    cpi = valid_cpi(text)
    if cpi is None:
        raise argparse.ArgumentTypeError(f"CPI must be a number from {CPI_MIN:g} to {CPI_MAX:g}, got {text!r}")
    return cpi


def load_student_or_exit(conn, student_id):
    student = db.load_student(conn, student_id)
    if student is None:
        sys.exit(f"Unknown student {student_id!r}. Try --student S01.")
    return student


def cmd_plan(kb, args):
    conn = db.open_db(kb)
    student = load_student_or_exit(conn, args.student)
    plan = plan_for(student, kb, args.cpi)
    if not hard_ok(plan["checks"]):
        # Never show an invalid plan. This means a planner bug, not a student problem.
        sys.exit(f"Planner produced an invalid plan (failed: {failed_ids(plan['checks'])}); not shown.")
    llm = LLM(conn, offline=args.offline, show_context=args.show_context)
    whys = llm_whys(plan, kb, student, llm)
    print(render_plan(plan, student, kb, whys))
    if not plan["what_if"]:
        db.save_plan(conn, plan)
    print("\n" + llm.summary())


def cmd_chat(kb, args):
    conn = db.open_db(kb)
    load_student_or_exit(conn, args.student)
    llm = LLM(conn, offline=args.offline, show_context=args.show_context)
    chat.run(conn, kb, args.student, llm, logo=startup_logo(args.no_logo), type_ms=type_delay_ms(args.no_typing))


def cmd_reset(kb, args):
    conn = db.rebuild(kb)
    db.reset(conn, kb)
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("students", "completed_courses", "facts")}
    print(f"Database reset to seed state: {db.DB_PATH}")
    print(f"  {counts['students']} student, {counts['completed_courses']} completed courses, "
          f"{counts['facts']} profile facts")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m buddy", description="Buddy Zero learning buddy")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="print the profile, the multi-semester plan and the rule checks")
    p.add_argument("--student", default="S01")
    p.add_argument("--cpi", type=cpi_arg, help="what-if: plan as if the CPI were this value (0-10)")
    c = sub.add_parser("chat", help="multi-turn chat with memory")
    c.add_argument("--student", default="S01")
    c.add_argument("--no-logo", action="store_true", help="do not print the logo at the start")
    c.add_argument("--no-typing", action="store_true", help="print replies at once (no typewriter effect)")
    for cmd in (p, c):
        cmd.add_argument("--offline", action="store_true", help="do not call the LLM; use templates")
        cmd.add_argument("--show-context", nargs="?", const="readable", choices=["readable", "raw"],
                         help="print what is sent to the LLM: readable (default) or raw JSON (--show-context=raw)")
    sub.add_parser("reset", help="restore the database to the seed state")
    args = parser.parse_args(argv)
    load_dotenv()          # LLM_MODEL / LLM_API_KEY / LLM_API_BASE from .env

    try:
        kb = load_kb()
    except KBError as e:
        sys.exit(f"Cannot start: {e}")
    for note in kb["warnings"]:          # e.g. a rule in rules.json that no check implements
        print(f"[buddy] data warning: {note}", file=sys.stderr)

    try:
        {"plan": cmd_plan, "chat": cmd_chat, "reset": cmd_reset}[args.command](kb, args)
    except KeyboardInterrupt:      # Ctrl+C outside the chat loop (e.g. while waiting for the LLM)
        sys.exit("\nStopped.")
    except db.DBError as e:
        sys.exit(f"Cannot start: {e}")


if __name__ == "__main__":
    main()
