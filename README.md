# Buddy Zero

```text
      _______
     /\  ◆  /\        ___         _    _           ____
    /__\___/__\      | _ )_  _ __| |__| |_  _     |_  /___ _ _ ___
       (o o)         | _ \ || / _` / _` | || |     / // -_) '_/ _ \
       ( ▿ )         |___/\_,_\__,_\__,_|\_, |    /___\___|_| \___/
       /|_|\                             |__/
    learning buddy · IIT Patna
```

A small learning buddy (terminal CLI) for one student at IIT Patna: **S01**, a fictional
Mechanical B.Tech student who wants ML but has weak maths grades. Track: **Personalisation**.

The plan is built and checked by code against real IIT Patna courses and rules; the LLM only
parses chat messages, phrases the "why" for items the code already chose, and answers side questions.

## Run

Python 3.11+ (built and tested on 3.14).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your OpenRouter key in LLM_API_KEY

python -m buddy plan --student S01      # profile + trust, gaps, Sem 4-7 plan, skips, rule checks, tokens
python -m buddy chat --student S01      # multi-turn chat with memory
```

Other commands and flags:

| Command | What it does |
|---|---|
| `python -m buddy reset` | restore the database to the seed state (keeps the LLM cache) |
| `--cpi 8.1` (plan) | what-if: plan as if the CPI were 8.1; overload unlocks. Not saved |
| `--show-context` (plan, chat) | before every LLM call, print the purpose, an approximate token count, the system prompt as wrapped text and the user content pretty-printed |
| `--show-context=raw` (plan, chat) | the same, but the exact messages as raw JSON |
| `--offline` (plan, chat) | never call the LLM; template text only |
| `--no-typing` (chat) | print replies at once; the typewriter effect is also off when output is not a terminal, and `BUDDY_TYPE_MS` sets its speed in ms per character (default 8, `0` = off) |
| `--no-logo` (chat) | skip the start-up logo (it is also skipped when output is not a terminal; `NO_COLOR` turns colour off) |
| `python -m pytest` | run the tests (no network needed) |

Without an `LLM_API_KEY` the buddy runs in offline mode and says so in one line.

## Model

Tuned and tested on **`openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`** (the default in `.env.example`).
All calls go through LiteLLM `completion()`; the model, key and endpoint come only from the env vars
`LLM_MODEL`, `LLM_API_KEY` and `LLM_API_BASE` (optional). No embeddings are used.

Approximate tokens and latency per call, from `logs/llm_calls.jsonl`, and the limits used
(`LIMITS` / `DEFAULT_LIMITS` in `buddy/llm.py`):

| Call | Prompt | Completion | Observed latency | Timeout × attempts |
|---|---|---|---|---|
| `explain` (whole plan, one call) | ~1,700-1,850 | ~1,700-1,800 | 27-49 s | 60 s × 2 |
| `intent` (each chat message) | ~800-1,150 | ~70-170 | 1.5-8 s | 20 s × 3 |
| `side_question` | ~450-650 | ~150-300 | 6-11 s | 20 s × 3 |
| `course_question` (one course's topics) | ~470 | ~450-800 | 8-12 s | 20 s × 3 |
| `topic_search` (only the KB matches code found) | ~270 | ~260 | ~4 s | 20 s × 3 |
| `self_report` (extract one fact; only the message + skill names) | ~260 | ~130 | ~2.5 s | 20 s × 3 |
| `gap_advice` (≤ 2 lines, after code lists the gaps) | not measured (rate-limited; served from cache) | | | 20 s × 3 |
| `eligibility` (rephrase the code's answer) | not measured (rate-limited; served from cache) | | | 20 s × 3 |

Measured on 2026-11-06 with `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free` (one full pass: `plan` plus a
6-message chat; every call `ok`, no retries). A chat message costs one `intent` call plus at most one other call.
Completion counts include the model's reasoning tokens. Cached repeats cost 0 tokens and no time. Retries back off
2 s, 4 s (+ jitter) and print a "model is slow, retrying" line; after the last attempt the template text is used.

## Where each kind of data lives

| Data | Where | Notes |
|---|---|---|
| Courses (15) with credits, prerequisites, overlaps, skills, PDF page sources | `data/courses.json` | institute data, read-only |
| Academic rules R1-R7 with params, CPI formula, semester credits | `data/rules.json` | institute data; the checker reads `params` from here |
| Source PDFs (titles + URLs) | `data/sources.json` | every `src` key used in the other files |
| Seed student profile with source of every fact, `trust_policy` | `data/student_profile.json` | seed only; copied into the DB at startup |
| Buddy policy: gap thresholds, self-declared handling, skill keywords, selection weights | `data/policy.json` | our own choices, kept apart from institute data |
| Long-term memory: profile facts (source + trust), completed courses, conversation turns, rolling summary, saved plans (with input hash), LLM response cache | `data/buddy.db` (SQLite) | created from the seed on first run; `reset` restores it |
| LLM call log: time, purpose, tokens, latency, cache hit, retries, outcome | `logs/llm_calls.jsonl` | one JSON line per call |
| Problem statements | `docs/` | |

**To change data:** edit `data/*.json`, then run `python -m buddy reset` to apply. The student profile is
copied into `data/buddy.db` at the first run, so edits to `student_profile.json` only take effect after a reset.
Grades live only in `completed_courses`; the graded evidence text is rebuilt from them.

**Learning from chat:** when the student says something about themselves ("I'm good at linear algebra",
"I scored 85% on a probability quiz", "I prefer hands-on courses", "I have 8 hours a week"), the LLM only
extracts one fact; code validates it, appends it to `facts` (origin `chat`, with the quote and a timestamp,
trust from `trust_policy`) and re-plans. Claims are `self_declared` (trust low); an explicit score is stored as
`tested` but `verified = 0`. Graded facts are never changed from chat, and `reset` removes all learned facts.

Keys starting with `_` in the JSON files are notes for humans; the loader drops them, so code never
reads them and they never reach the LLM.

## Code map

| Module | Job |
|---|---|
| `buddy/kb.py` | load + validate the JSON files; refuse to start on bad data |
| `buddy/db.py` | SQLite schema, seed, reset, memory helpers |
| `buddy/profile.py` | trust resolution, conflicts, gaps, strengths (code, from `policy.json`) |
| `buddy/cpi.py` | CPI formula and SPI needed to unlock overload |
| `buddy/rules.py` | the plan checker: one function per rule (KB checks + R1-R7) |
| `buddy/planner.py` | pure deterministic planner with reason codes and sources |
| `buddy/explain.py` | reason-code templates + validated LLM explanations |
| `buddy/context.py` | `build_context(purpose)`: exactly what each LLM call gets |
| `buddy/llm.py` | the only LLM wrapper: retries, timeout, JSON repair, cache, log |
| `buddy/chat.py` | chat loop: intents, handlers, side questions, injection refusal |
| `buddy/render.py` | terminal output |

## Adding a rule

1. Add an entry to `data/rules.json` (`id`, `kind` hard/soft/info, `statement`, `quote`, `params`, `source` with a
   `pdf_page`).
2. Add one small function to `buddy/rules.py`, `check_<id>(items, student, kb, cpi)`, that reads its numbers from
   `params(kb, "<id>")` and returns a list of problem strings (empty = passed).
3. Register it in `CHECKS` in `rules.py` with kind `None` (so the kind comes from rules.json).

A rule in `rules.json` without a check is reported at start-up as "NOT enforced", so it can't be silently ignored.

## Changing a rule

Rule numbers live in `data/rules.json` `params` (and `kind`). For example, set
`R4_OVERLOAD.params.min_cpi` to `7.0` and run `python -m buddy plan`: overload unlocks with the real CPI
of 7.42, and the plan and the rule checks change with no code edit.
