"""The LLM wrapper survives rate limits, timeouts and broken JSON. All mocked, no network."""
import json
from types import SimpleNamespace

import litellm
import pytest

from buddy import llm as llm_module
from buddy.llm import LLM, parse_json, unknown_codes

MSGS = [{"role": "user", "content": "hi"}]


def reply(text, p=10, c=5, finish="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=p, completion_tokens=c))


def script(monkeypatch, *steps):
    """Make completion() play the given steps in order: an exception to raise or a text to return."""
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        step = steps[len(calls) - 1]
        if isinstance(step, Exception):
            raise step
        return reply(step)
    monkeypatch.setattr(llm_module, "completion", fake)
    return calls


@pytest.fixture
def client(monkeypatch, tmp_path, conn):
    monkeypatch.setenv("LLM_MODEL", "openrouter/test/model:free")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    c = LLM(conn=conn, log_path=tmp_path / "calls.jsonl")
    c.sleeps = []
    c.sleep = c.sleeps.append       # record backoff delays instead of waiting
    return c


def log_lines(client):
    return [json.loads(line) for line in client.log_path.read_text().splitlines()]


def rate_limit():
    return litellm.RateLimitError("429 Too Many Requests", llm_provider="openrouter", model="m")


def timeout_error():
    return litellm.Timeout("timed out", model="m", llm_provider="openrouter")


def test_429_is_retried_with_growing_backoff(client, monkeypatch, capsys):
    calls = script(monkeypatch, rate_limit(), rate_limit(), "hello")
    assert client.ask("side_question", MSGS) == "hello"
    out = capsys.readouterr().out
    assert out.count("retrying") == 1 and "model is busy (rate-limited), retrying…" in out
    assert len(calls) == 3
    assert len(client.sleeps) == 2 and client.sleeps[1] > client.sleeps[0]
    rec = log_lines(client)[-1]
    assert (rec["retries"], rec["outcome"], rec["total_tokens"]) == (2, "ok", 15)


def test_timeout_is_retried_and_passes_explicit_timeout(client, monkeypatch):
    calls = script(monkeypatch, timeout_error(), "hello")
    assert client.ask("side_question", MSGS) == "hello"
    assert calls[0]["timeout"] == llm_module.DEFAULT_LIMITS[0]
    assert calls[0]["temperature"] == 0


def test_all_retries_fail_returns_none_without_crashing(client, monkeypatch, capsys):
    script(monkeypatch, *[rate_limit()] * llm_module.LIMITS["explain"][1])
    assert client.ask("explain", MSGS) is None
    assert "using template text" in capsys.readouterr().out
    assert log_lines(client)[-1]["outcome"].startswith("gave up")


def test_auth_error_is_not_retried(client, monkeypatch):
    calls = script(monkeypatch, litellm.AuthenticationError("bad key", llm_provider="openrouter", model="m"))
    assert client.ask("explain", MSGS) is None
    assert len(calls) == 1


def test_json_in_code_fences_is_repaired(client, monkeypatch):
    script(monkeypatch, 'Sure! ```json\n{"a": 1}\n``` hope that helps')
    assert client.ask("intent", MSGS, want_json=True) == {"a": 1}


def test_broken_json_is_re_asked_once(client, monkeypatch):
    calls = script(monkeypatch, '{"a": 1,,', '{"a": 2}')
    assert client.ask("intent", MSGS, want_json=True) == {"a": 2}
    assert "not valid JSON" in calls[1]["messages"][-1]["content"]


def test_broken_json_twice_falls_back(client, monkeypatch):
    script(monkeypatch, "no json here", "still none")
    assert client.ask("intent", MSGS, want_json=True) is None
    assert log_lines(client)[-1]["outcome"].startswith("bad_json")


def test_validator_rejects_unknown_course_code(client, monkeypatch):
    script(monkeypatch, "Take CS9999 next.")
    assert client.ask("side_question", MSGS, validate=lambda t: unknown_codes(t, {"CS2207"})) is None
    assert "rejected" in log_lines(client)[-1]["outcome"]


def test_cache_hit_skips_the_model(client, monkeypatch):
    calls = script(monkeypatch, "hello")
    assert client.ask("side_question", MSGS) == "hello"
    assert client.ask("side_question", MSGS) == "hello"
    assert len(calls) == 1
    assert log_lines(client)[-1]["cache_hit"] is True
    assert "1 cached" in client.summary()


def test_no_key_means_offline(tmp_path, capsys):
    c = LLM(log_path=tmp_path / "calls.jsonl")
    assert c.ask("explain", MSGS) is None
    assert "Offline mode (no LLM_API_KEY set)" in capsys.readouterr().out
    assert c.summary().startswith("LLM: offline")


def test_parse_json_and_unknown_codes():
    assert parse_json('text {"x": [1]} more {"y": 2}') == ({"x": [1]}, None)
    assert parse_json("")[0] is None
    assert unknown_codes("CS2207 then CS9999 and ME3101", {"CS2207", "ME3101"}) == ["CS9999"]


def test_limits_per_purpose():
    assert llm_module.LIMITS == {"explain": (60, 2)} and llm_module.DEFAULT_LIMITS == (20, 3)


@pytest.mark.parametrize("purpose, timeout, attempts", [("explain", 60, 2), ("intent", 20, 3),
                                                        ("side_question", 20, 3)])
def test_each_purpose_uses_its_own_timeout_and_attempts(client, monkeypatch, purpose, timeout, attempts):
    calls = script(monkeypatch, *[timeout_error() for _ in range(attempts)])
    assert client.ask(purpose, MSGS) is None
    assert len(calls) == attempts and all(c["timeout"] == timeout for c in calls)
    assert log_lines(client)[-1]["outcome"] == f"gave up after {attempts} attempts: Timeout"


def test_truncated_reply_is_not_re_asked(client, monkeypatch):
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return reply('{"a": "cut off mid-str', finish="length")
    monkeypatch.setattr(llm_module, "completion", fake)
    assert client.ask("explain", MSGS, want_json=True) is None
    assert len(calls) == 1
    rec = log_lines(client)[-1]
    assert rec["outcome"] == "truncated: finish_reason=length" and rec["total_tokens"] == 15


def test_timeout_retry_line_says_slow_once(client, monkeypatch, capsys):
    script(monkeypatch, timeout_error(), timeout_error(), "hello")
    assert client.ask("side_question", MSGS) == "hello"
    out = capsys.readouterr().out
    assert out.count("retrying") == 1 and "model is slow, retrying…" in out
