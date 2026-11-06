"""What goes into each LLM call, and how LLM explanations are validated."""
import json
from types import SimpleNamespace

import pytest

from buddy import llm as llm_module
from buddy.context import build_context
from buddy.explain import item_key, llm_whys
from buddy.llm import LLM
from buddy.planner import plan_for


@pytest.fixture
def plan(student, kb):
    return plan_for(student, kb)


@pytest.fixture
def online(monkeypatch, tmp_path, conn):
    monkeypatch.setenv("LLM_MODEL", "openrouter/test/model:free")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    return LLM(conn=conn, log_path=tmp_path / "calls.jsonl")


def answer_with(monkeypatch, make_text):
    def fake(**kwargs):
        text = make_text(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))
    monkeypatch.setattr(llm_module, "completion", fake)


def keys_of(plan):
    return [item_key(e) for e in plan["items"]] + \
           [item_key(n) for n in plan["not_possible"] if n.get("requested")]


def test_explain_context_is_scoped(plan):
    msgs = build_context("explain", rows=[{"key": "k", "code": "CS2207"}], diag=plan["diagnosis"])
    text = json.dumps(msgs)
    assert "Numerical Linear Algebra" not in text      # no other KB courses
    assert '"grade"' not in text                       # no raw grade records
    assert "linear algebra" in text and "graded (trust high)" in text


def test_intent_context_has_no_profile(kb):
    text = json.dumps(build_context("intent", kb=kb, message="hi", turns=[]))
    assert "CS3103" in text and "Machine Learning" in text   # code -> title map
    assert "7.42" not in text and "Rohan" not in text


def test_side_question_context_has_plan_and_summary(plan):
    msgs = build_context("side_question", plan=plan, diag=plan["diagnosis"], question="what's backprop?",
                         summary="asked for CS3103 in Sem 4: refused", turns=[])
    text = msgs[1]["content"]
    assert "CS2207 Introduction to Data Science (Sem 4, IDE-I)" in text
    assert "refused" in text and "<student_message>what's backprop?</student_message>" in text


def test_good_llm_explanations_are_used(plan, student, kb, online, monkeypatch):
    answer_with(monkeypatch, lambda m: json.dumps({k: f"Nice reason for {k.split('@')[0]}." for k in keys_of(plan)}))
    whys = llm_whys(plan, kb, student, online)
    assert whys[item_key(plan["items"][0])] == f"Nice reason for {plan['items'][0]['code']}."


def test_explanation_with_invented_code_falls_back(plan, student, kb, online, monkeypatch):
    answer_with(monkeypatch, lambda m: json.dumps({k: "Also take CS9999." for k in keys_of(plan)}))
    assert llm_whys(plan, kb, student, online) == {}


def test_explanation_missing_a_key_falls_back(plan, student, kb, online, monkeypatch):
    answer_with(monkeypatch, lambda m: json.dumps({keys_of(plan)[0]: "only one"}))
    assert llm_whys(plan, kb, student, online) == {}


def test_offline_gives_templates(plan, student, kb, tmp_path):
    assert llm_whys(plan, kb, student, LLM(offline=True, log_path=tmp_path / "x.jsonl")) == {}


def test_llm_saying_closes_for_a_helps_only_course_falls_back(plan, student, kb, online, monkeypatch):
    def text(k):
        return "This closes your probability gap." if k.startswith("ME2204") else f"Fine reason for {k[:6]}."
    answer_with(monkeypatch, lambda m: json.dumps({k: text(k) for k in keys_of(plan)}))
    assert llm_whys(plan, kb, student, online) == {}


def test_llm_text_without_numbers_still_shows_the_options(plan, student, kb, online, monkeypatch):
    from buddy.render import render_plan
    answer_with(monkeypatch, lambda m: json.dumps({k: "Sorry, not this time." for k in keys_of(plan)}))
    whys = llm_whys(plan, kb, student, online)
    assert whys[item_key(plan["not_possible"][0])] == "Sorry, not this time."
    out = render_plan(plan, student, kb, whys)
    block = out[out.index("✘ CS3103"):out.index("✘ CS2103")]
    assert "Sorry, not this time." in block
    assert "Best options:" in block and "at least 9.82" in block and "at least 8.62" in block
    assert block.count("8.62") == 1


def test_chat_refusal_keeps_the_options_when_llm_drops_them(conn, kb, tmp_path, monkeypatch):
    from buddy.chat import Chat
    monkeypatch.setenv("LLM_MODEL", "openrouter/test/model:free")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")

    def fake(**kwargs):
        system = kwargs["messages"][0]["content"]
        if "Classify" in system:
            text = json.dumps({"intent": "request_course", "course_codes": ["CS3103"], "semester": 4})
        else:
            keys = json.loads(system[system.index("exactly these keys: ") + 20:])
            text = json.dumps({k: "Sorry, not this time." for k in keys})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))
    monkeypatch.setattr(llm_module, "completion", fake)
    chat = Chat(conn, kb, "S01", LLM(conn=conn, log_path=tmp_path / "calls.jsonl"))
    reply, _ = chat.handle("can I take CS3103 in sem 4")
    assert "Sorry, not this time." in reply and "9.82" in reply and "8.62" in reply


# --- --show-context ------------------------------------------------------------------

def test_readable_context_is_plain_text_and_pretty_json(plan):
    from buddy.context import format_context
    msgs = build_context("side_question", plan=plan, diag=plan["diagnosis"], question="what is backprop?",
                         cpi="Your CPI is 7.42 after Semester 3 (66 credits).", turns=[])
    out = format_context("side_question", msgs)
    lines = out.splitlines()
    assert lines[1].startswith("=== context for 'side_question': 2 messages, ~") and "tokens" in lines[1]
    assert lines[2] == "[system]" and lines[3].startswith("You are Buddy Zero")
    assert '\\"' not in out and "\\n" not in out                       # no escaped JSON strings
    assert '\n  "goal": "Become an ML engineer' in out                   # user content pretty-printed
    assert out.rstrip().endswith("====================")
    assert max(len(ln) for ln in lines if not ln.startswith(("  ", "{", "}", "<"))) <= 100   # wrapped system text


def test_raw_context_is_the_exact_json(kb):
    from buddy.context import format_context
    msgs = build_context("intent", kb=kb, message="hi", turns=[])
    raw = format_context("intent", msgs, "raw")
    assert raw.startswith("\n--- context sent for 'intent' (raw) ---")
    assert json.loads(raw.split("---\n", 1)[1].rsplit("\n---", 1)[0]) == msgs


def test_approx_tokens_is_chars_over_four():
    from buddy.context import approx_tokens
    assert approx_tokens([{"role": "user", "content": "x" * 400}]) == 100


def test_llm_show_context_modes(tmp_path, capsys):
    assert LLM(offline=True, show_context=True, log_path=tmp_path / "a.jsonl").show_context == "readable"
    assert LLM(offline=True, show_context="raw", log_path=tmp_path / "b.jsonl").show_context == "raw"
    assert LLM(offline=True, show_context=None, log_path=tmp_path / "c.jsonl").show_context is None
    LLM(offline=True, show_context="readable", log_path=tmp_path / "d.jsonl").ask(
        "intent", [{"role": "user", "content": '{"a": 1}'}])
    assert "=== context for 'intent'" in capsys.readouterr().out


def test_cli_rejects_an_unknown_show_context_mode(capsys):
    from buddy.__main__ import main
    with pytest.raises(SystemExit) as e:
        main(["plan", "--show-context=bogus"])
    assert e.value.code == 2 and "invalid choice" in capsys.readouterr().err
