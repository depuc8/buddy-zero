"""CLI entry point: python -m buddy <command>."""
import argparse
import sys

from buddy import db
from buddy.kb import KBError, load_kb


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
    sub.add_parser("reset", help="restore the database to the seed state")
    args = parser.parse_args(argv)

    try:
        kb = load_kb()
    except KBError as e:
        sys.exit(f"Cannot start: {e}")

    {"reset": cmd_reset}[args.command](kb, args)


if __name__ == "__main__":
    main()
