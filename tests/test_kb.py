import json
import shutil

import pytest

from buddy.kb import DATA_DIR, FILES, KBError, load_kb


@pytest.fixture
def data_copy(tmp_path):
    """A private copy of the data folder that a test can break."""
    for name in FILES:
        shutil.copy(DATA_DIR / f"{name}.json", tmp_path / f"{name}.json")
    return tmp_path


def edit(folder, name, change):
    path = folder / f"{name}.json"
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def course(data, code):
    return next(c for c in data["courses"] if c["code"] == code)


def test_real_kb_loads():
    kb = load_kb()
    assert len(kb["courses"]) == 15
    assert set(kb["rules"]) >= {"R1_PREREQ", "R4_OVERLOAD", "R7_NPTEL_INTERNSHIP"}
    assert kb["profile"]["student"]["id"] == "S01"


def test_notes_and_answer_keys_are_dropped():
    kb = load_kb()
    text = json.dumps({k: v for k, v in kb.items() if k != "warnings"})
    assert "_expected_resolution" not in text
    assert "_why_it_is_interesting" not in text
    assert "_prerequisite_note" not in text


def test_unknown_prerequisite_is_rejected(data_copy):
    edit(data_copy, "courses", lambda d: course(d, "ME3101")["official_prerequisites"].append("CS9999"))
    with pytest.raises(KBError, match="CS9999"):
        load_kb(data_copy)


def test_unknown_source_key_is_rejected(data_copy):
    edit(data_copy, "courses", lambda d: course(d, "CS2207")["source"].append({"src": "WIKI", "pdf_page": 1}))
    with pytest.raises(KBError, match="WIKI"):
        load_kb(data_copy)


def test_department_mismatch_is_rejected(data_copy):
    edit(data_copy, "student_profile", lambda d: d["student"].update(department="Civil Engineering"))
    with pytest.raises(KBError, match="R3 student_dept"):
        load_kb(data_copy)


def test_missing_rule_is_rejected(data_copy):
    edit(data_copy, "rules", lambda d: d.update(rules=[r for r in d["rules"] if r["id"] != "R5_FIRST_YEAR_CLEARED"]))
    with pytest.raises(KBError, match="R5_FIRST_YEAR_CLEARED"):
        load_kb(data_copy)


def test_policy_must_cover_every_profile_skill(data_copy):
    edit(data_copy, "policy", lambda d: d["skill_keywords"].pop("python"))
    with pytest.raises(KBError, match="python"):
        load_kb(data_copy)


def test_one_way_overlap_is_only_a_warning(data_copy):
    edit(data_copy, "courses", lambda d: course(d, "ME3105").update(overlaps_with=[]))
    kb = load_kb(data_copy)
    assert any("MA2206 -> ME3105" in w for w in kb["warnings"])


@pytest.mark.parametrize("file, change, message", [
    ("courses", lambda d: d["courses"][0].pop("code"), "courses.json: missing field 'code'"),
    ("courses", lambda d: course(d, "CS2207").update(credits="three"), "CS2207: credits must be a number"),
    ("courses", lambda d: course(d, "CS2207").update(offered_in={"basis": "x"}), "offered_in.semesters must be a list"),
    ("courses", lambda d: course(d, "CS2207").update(source=[]), "CS2207: needs at least one source"),
    ("courses", lambda d: course(d, "CS2207").update(source=[{"src": "CSE"}]), "CS2207: no source gives a pdf_page"),
    ("rules", lambda d: d["rules"][0].update(source=[]), "R1_PREREQ: needs at least one source"),
    ("policy", lambda d: d.pop("gap_match"), "policy.json: missing field 'gap_match'"),
    ("student_profile", lambda d: d["student"].pop("cpi"), "student_profile.json: missing field 'cpi'"),
])
def test_broken_data_gives_a_clear_kberror(data_copy, file, change, message):
    edit(data_copy, file, change)
    with pytest.raises(KBError) as e:
        load_kb(data_copy)
    assert message in str(e.value)


def test_corrupt_database_gives_a_one_line_message_and_reset_rebuilds_it(tmp_path):
    from buddy import db
    path = tmp_path / "buddy.db"
    path.write_bytes(b"this is not a sqlite file" * 100)
    kb = load_kb()
    with pytest.raises(db.DBError) as e:
        db.open_db(kb, path)
    assert "python -m buddy reset" in str(e.value) and "\n" not in str(e.value)
    conn = db.rebuild(kb, path)
    assert db.load_student(conn, "S01")["cpi"]["value"] == 7.42


def test_rule_without_a_check_is_warned_about(data_copy):
    new_rule = {"id": "R8_NEW", "kind": "hard", "statement": "x", "quote": "x", "params": {},
                "source": [{"src": "ORD", "pdf_page": 1, "clause": "x"}]}
    edit(data_copy, "rules", lambda d: d["rules"].append(new_rule))
    kb = load_kb(data_copy)
    assert any("R8_NEW" in w and "NOT enforced" in w for w in kb["warnings"])


def test_rule_ids_come_from_the_checker():
    from buddy.kb import RULE_IDS
    assert RULE_IDS == ["R1_PREREQ", "R2_IDE_SLOTS", "R3_IDE_ELIGIBILITY", "R4_OVERLOAD",
                        "R5_FIRST_YEAR_CLEARED", "R6_COURSE_COUNT", "R7_NPTEL_INTERNSHIP"]
    assert load_kb()["warnings"] == []
