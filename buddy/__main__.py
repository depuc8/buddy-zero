"""CLI entry point: python -m buddy <command>."""
import argparse
import sys

from buddy import db
from buddy.kb import KBError, load_kb
from buddy.planner import plan_for
from buddy.render import render_plan
from buddy.rules import failed_ids, hard_ok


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
    print(render_plan(plan, student, kb))
    if not plan["what_if"]:
        db.save_plan(conn, plan)


def cmd_reset(kb, args):
    conn = db.open_db(kb)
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
    p.add_argument("--cpi", type=float, help="what-if: plan as if the CPI were this value")
    sub.add_parser("reset", help="restore the database to the seed state")
    args = parser.parse_args(argv)

    try:
        kb = load_kb()
    except KBError as e:
        sys.exit(f"Cannot start: {e}")

    {"plan": cmd_plan, "reset": cmd_reset}[args.command](kb, args)


if __name__ == "__main__":
    main()
