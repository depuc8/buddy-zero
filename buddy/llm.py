"""The one LLM wrapper. Every LLM call in the buddy goes through LLM.ask().

- model / key / endpoint come only from env vars LLM_MODEL, LLM_API_KEY, LLM_API_BASE
- temperature 0 + a response cache keyed by sha256(model, messages, params)
- rate limit / timeout / server errors: retry with exponential backoff + jitter
- JSON: parse -> light repair -> re-ask once with the error -> give up (caller uses a template)
- a validator can reject the output (e.g. unknown course codes) -> caller uses a template
- every call is logged to logs/llm_calls.jsonl
ask() returns None whenever the caller should fall back to its template.
"""
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import litellm
from litellm import completion

from buddy.context import format_context

litellm.suppress_debug_info = True

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "llm_calls.jsonl"
# (timeout per attempt in seconds, max attempts), per call purpose. All latency limits live here.
# - explain: one call writes the whole plan's text (~1,700 tokens out incl. reasoning); real calls took
#   29-49 s, so it needs a long timeout. Only 2 attempts, so the worst case stays near 2 min, not 4.
# - everything else (intent, side_question, course_question): real calls took 3-12 s, so 20 s is ample
#   and a failure falls back to the template quickly (worst case about 3 x 20 s + backoff).
LIMITS = {"explain": (60, 2)}
DEFAULT_LIMITS = (20, 3)
BACKOFF_BASE_S = 2.0
PARAMS = {"temperature": 0, "max_tokens": 3000}   # room for reasoning tokens + the JSON
RETRYABLE = (litellm.RateLimitError, litellm.Timeout, litellm.APIConnectionError,
             litellm.ServiceUnavailableError, litellm.InternalServerError)
CODE_RE = re.compile(r"\b[A-Z]{2}\d{4}\b")


def parse_json(text):
    """Parse a JSON object, repairing the usual free-model damage. Returns (obj, error)."""
    if not text:
        return None, "empty reply"
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass
    cleaned = re.sub(r"```(?:json)?", "", text)          # strip code fences
    start = cleaned.find("{")
    if start == -1:
        return None, "no JSON object found"
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])   # first {...}, ignore the rest
        return obj, None
    except json.JSONDecodeError as e:
        return None, str(e)


def unknown_codes(text, allowed):
    """Course codes mentioned in text that are not in the allowed set."""
    return sorted(set(CODE_RE.findall(text)) - set(allowed))


class LLM:
    def __init__(self, conn=None, offline=False, show_context=None, log_path=LOG_PATH):
        """show_context: None (off), 'readable' or 'raw'; True means 'readable'."""
        self.model = os.environ.get("LLM_MODEL")
        self.api_key = os.environ.get("LLM_API_KEY")
        self.api_base = os.environ.get("LLM_API_BASE") or None
        self.conn = conn                  # SQLite connection for the cache (optional)
        self.show_context = "readable" if show_context is True else show_context or None
        self.log_path = Path(log_path)
        self.sleep = time.sleep           # tests replace this to avoid waiting
        self.offline_reason = ("--offline flag" if offline else
                               "no LLM_API_KEY set" if not self.api_key else
                               "no LLM_MODEL set" if not self.model else None)
        self.notice_shown = False
        self.retry_shown = False            # chat resets this for every message
        self.stats = {"calls": 0, "cache_hits": 0, "fallbacks": 0, "prompt": 0, "completion": 0, "seconds": 0.0}

    # --- public -------------------------------------------------------------

    def ask(self, purpose, messages, want_json=False, validate=None):
        """Return the reply (str, or dict if want_json) or None = use your template."""
        if self.show_context:
            print(format_context(purpose, messages, self.show_context))
        if self.offline_reason:
            self.stats["fallbacks"] += 1
            self.notice(f"Offline mode ({self.offline_reason}): using template text.")
            return None

        key = hashlib.sha256(json.dumps([self.model, messages, PARAMS, want_json]).encode()).hexdigest()
        cached = self.cache_get(key)
        if cached is not None:
            self.stats["cache_hits"] += 1
            self.log(purpose, {}, 0.0, cache_hit=True, retries=0, outcome="ok")
            return cached

        started = time.monotonic()
        text, usage, retries, error = self.call(messages, purpose)
        result, outcome = None, error or "ok"
        if text is not None:
            result, outcome, more = self.interpret(text, messages, want_json, validate, purpose)
            usage = {k: usage.get(k, 0) + more.get(k, 0) for k in ("prompt_tokens", "completion_tokens")}
        seconds = time.monotonic() - started
        self.log(purpose, usage, seconds, cache_hit=False, retries=retries, outcome=outcome)

        if result is None:
            self.stats["fallbacks"] += 1
            self.notice(f"LLM unavailable for '{purpose}' ({outcome}): using template text.")
            return None
        self.cache_put(key, result)
        return result

    def summary(self):
        s = self.stats
        if self.offline_reason:
            return f"LLM: offline ({self.offline_reason}), 0 tokens, templates used."
        return (f"LLM: {s['calls']} API requests, {s['cache_hits']} cached, {s['fallbacks']} fell back to templates | "
                f"tokens: prompt {s['prompt']}, completion {s['completion']}, "
                f"total {s['prompt'] + s['completion']} | {s['seconds']:.1f}s")

    # --- internals ----------------------------------------------------------

    def call(self, messages, purpose):
        """One logical call with retries. Returns (text, usage, retries, error)."""
        timeout_s, max_attempts = LIMITS.get(purpose, DEFAULT_LIMITS)
        retries = 0
        for attempt in range(max_attempts):
            try:
                self.stats["calls"] += 1
                r = completion(model=self.model, messages=messages, api_key=self.api_key,
                               api_base=self.api_base, timeout=timeout_s, **PARAMS)
                usage = {"prompt_tokens": r.usage.prompt_tokens or 0,
                         "completion_tokens": r.usage.completion_tokens or 0}
                if getattr(r.choices[0], "finish_reason", None) == "length":
                    # cut off at max_tokens: asking again with the same limit would be cut off again
                    return None, usage, retries, "truncated: finish_reason=length"
                return r.choices[0].message.content or "", usage, retries, None
            except RETRYABLE as e:
                if attempt == max_attempts - 1:
                    return None, {}, retries, f"gave up after {max_attempts} attempts: {type(e).__name__}"
                retries += 1
                if not self.retry_shown:     # at most one retry line per message
                    busy = isinstance(e, litellm.RateLimitError)
                    self.progress("model is busy (rate-limited), retrying…" if busy else "model is slow, retrying…")
                    self.retry_shown = True
                self.sleep(BACKOFF_BASE_S * 2 ** attempt + random.uniform(0, 1))   # jitter
            except Exception as e:   # auth, bad request, ...: retrying will not help
                return None, {}, retries, f"error: {type(e).__name__}"

    def interpret(self, text, messages, want_json, validate, purpose):
        """Parse / repair / re-ask / validate. Returns (result or None, outcome, extra usage)."""
        extra = {}
        result = text.strip()
        if want_json:
            result, err = parse_json(text)
            if result is None:
                retry_msgs = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"That was not valid JSON ({err}). "
                                                f"Reply with only the JSON object, nothing else."}]
                text2, extra, _, call_err = self.call(retry_msgs, purpose)
                result, err = parse_json(text2) if text2 is not None else (None, call_err)
                if result is None:
                    return None, f"bad_json: {err}", extra
            if not isinstance(result, dict):
                return None, "bad_json: not an object", extra
        if not result:
            return None, "empty reply", extra
        problem = validate(result) if validate else None
        if problem:
            return None, f"rejected: {problem}", extra
        return result, "ok", extra

    def cache_get(self, key):
        if self.conn is None:
            return None
        row = self.conn.execute("SELECT response_json FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_put(self, key, result):
        if self.conn is None:
            return
        self.conn.execute("INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, datetime('now'))",
                          (key, self.model, json.dumps(result)))
        self.conn.commit()

    def log(self, purpose, usage, seconds, cache_hit, retries, outcome):
        p, c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        self.stats["prompt"] += p
        self.stats["completion"] += c
        self.stats["seconds"] += seconds
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "purpose": purpose,
                  "model": self.model, "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c,
                  "latency_s": round(seconds, 2), "cache_hit": cache_hit, "retries": retries, "outcome": outcome}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def progress(self, text):
        """A dim status line so a slow free model doesn't look like a hang (dim only on a terminal)."""
        dim = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        print(f"\033[2m[buddy] {text}\033[0m" if dim else f"[buddy] {text}", flush=True)

    def notice(self, text):
        """Say it once per run, in one line."""
        if not self.notice_shown:
            print(f"[buddy] {text}")
            self.notice_shown = True
