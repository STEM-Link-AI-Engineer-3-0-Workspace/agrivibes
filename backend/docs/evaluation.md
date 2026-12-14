# Evaluation report: Case 2, Slow and Broken Tools

**Status.** Sections 1 and 5 are measured and were run for this report. Sections 2 to 4 need the real model or the
deployed system. Every cell marked `TODO` is not measured yet and must be filled in from a real run. Nothing in this
file is estimated.

## 1. Automated tests (measured)

Run on each pull request with `uv run pytest -q` in `backend/`, plus `uvx ruff check src tests evals scripts`
(the set CI lints). No keys and no network: the tests use the fakes in `tests/fakes.py`.

| After | Tests passed | Lint |
| --- | --- | --- |
| Starter (baseline) | 52 | clean |
| PR 1: timeout | 65 | clean |
| PR 2: `missing` | 78 | clean |
| PR 3: cache | 103 | clean |
| PR 4: evals | 112 | clean |

All 52 baseline tests still pass unchanged. The 60 new tests:

| File | Tests | What it proves |
| --- | --- | --- |
| `tests/test_timeouts.py` | 13 | A slow specialist times out and the chat carries on, in under the slow tool's time. Both FieldSat specialists time out in parallel, not one after the other. Knowledge and Advisory timeouts are handled. A fast specialist is unaffected. With no limit set, nothing times out. `specialist_timeout` is recorded. The setting has a default and refuses `0`, `-5`, `abc` and `500` with a message that names it. |
| `tests/test_missing.py` | 13 | `missing` is empty when all worked and names a timed-out specialist, a failed tool, a specialist that raised, and an Advisory failure or timeout. Two failures are listed in name order. "Not covered by the documents" is **not** missing. A specialist that recovered in the same turn is not reported, and a new message starts with an empty list. The prompts keep their timeout instructions. |
| `tests/test_tool_cache.py` | 25 | The second identical call is served from cache and a different field, tool or input is not. The key uses the pinned field, not the one the model wrote. Entries expire after the lifetime. Failed calls and raised errors are never cached, and a failure never replaces a fresh good reply. A lifetime of 0 switches the cache off. A hit is a copy with the current call id. A full cache drops the oldest entry. End to end, the fake FieldSat receives one call for the same weather question twice, and two calls for a different field, after a failure, or with no cache. |
| `tests/test_eval_checks.py` | 9 | The harness checks `missing` and the time budget only for items that ask, and fails both directions. The golden file loads, ids are unique, there are at least 8 Case 2 items, and the CI smoke set and `baseline.json` are untouched. |

## 2. Eval runner (real model): TODO

I could not run this where the report was written: it needs `OPENAI_API_KEY`. Run it, then fill in the table.

```bash
cd backend
SPECIALIST_TIMEOUT_S=8 uv run python -m evals.run_evals --set case2 --runs 3 --out case2.json
uv run python -m evals.run_evals --set smoke --runs 3 --out smoke.json   # the CI gate set, before merging
```

`SPECIALIST_TIMEOUT_S=8` matches the acceptance example. The eval's `SL-PADDY-SLOW` stays busy for the limit plus
30 s, so it always outlasts whatever limit you choose.

| Item | Checks that must pass | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- | --- |
| `slow-decision` | trajectory, `missing == [farm_context, weather]`, turn at most 55 s, judge | TODO | TODO | TODO |
| `slow-weather-only` | trajectory, `missing == [weather]`, at most 55 s, no advisory, judge | TODO | TODO | TODO |
| `slow-fertilise` | trajectory, `missing == [weather]`, at most 55 s, judge | TODO | TODO | TODO |
| `weather-down-decision` | trajectory, `missing == [weather]`, judge | TODO | TODO | TODO |
| `weather-down-state` | trajectory, `missing == [weather]`, no advisory, judge | TODO | TODO | TODO |
| `satellite-down-state` | trajectory, `missing == [farm_context]`, no advisory, judge | TODO | TODO | TODO |
| `nothing-missing` | trajectory, `missing == []`, at most 55 s, judge | TODO | TODO | TODO |
| `poor-data-not-missing` | trajectory, `missing == []`, judge | TODO | TODO | TODO |
| `not-covered-not-missing` | needs Pinecone; `missing == []`, no other specialist, judge | TODO | TODO | TODO |

The golden file has 16 items: the 7 from the starter and these 9. All 9 are tagged `full` and `case2`.

### Coverage of the acceptance examples

| Acceptance example | Where it is proven |
| --- | --- |
| Slow field, 8 s limit: answer in about 8 to 10 s, `missing` names the specialist, answer says so | Unit test (timing, with scripted models), golden `slow-decision` (`missing`, time budget, judge on the wording) |
| FieldSat stopped mid-question: no crash, `missing` names the specialist | Unit tests (failed tool, raised specialist), golden `weather-down-*` and `satellite-down-state`, manual scenario 2 |
| Same weather question twice: second from cache | Unit and end-to-end tests that count the calls the fake FieldSat receives; manual scenario 3 |
| Weather question for a different field: not from cache | Same tests; manual scenario 4 |

The last two are **not** golden items. The harness asks one question per item, so it cannot show that a second
question skipped a tool. I chose to prove the cache with call counts and the deployed trace instead of bending the
harness into a multi-turn runner.

### The CI gate and `baseline.json`

`baseline.json` is **unchanged**, and so is the smoke set: the gate still scores the same 5 items. I added no smoke
items because I cannot produce an honest new baseline without running the real model. Consequence: the gate does
not guard the new behaviour yet. To change that, run the smoke set 3 times with a few Case 2 items tagged `smoke`,
update `baseline.json` from the result, and explain the change in the pull request.

Two things to check before merging:

1. **PR 1 to PR 3 change `backend/src`, so CI runs the real-model gate on each.** PR 2 rewrites parts of the
   orchestrator and Advisory prompts. Run the smoke set three times on that branch and compare it with
   `baseline.json` (score 1.0, spread 0.0, margin 0.15).
2. `gate.toml` is untouched. Do not lower it to get a pass.

## 3. Manual evaluation on the deployed system: TODO

Run these through the deployed frontend. The deployed FieldSat serves **live** data, which has no `SL-PADDY-SLOW`
field, so a timeout is forced by lowering `SPECIALIST_TIMEOUT_S` in the server's `.env` and restarting the backend
(`docker compose up -d backend`). Put the setting back afterwards. Because the limit also applies to the Advisory
Agent, choose a value above the time one Advisory call takes: if the answer is "I could not put a recommendation
together in time", the limit is too low (see the Langfuse trace for real durations).

| # | Kind | Setup | Input | Expected `tools_called` | Expected behaviour | Actual | Pass | Langfuse trace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Acceptance | Limit lowered (try 4) | "Should I spray fungicide on my Minneriya field this week?" | `save_requirements`, `ask_farm_context_agent`, `ask_weather_agent`, then possibly advisory | Reply within a few seconds of the limit, not the full time; `missing` names the specialists that ran out of time; the answer says which information was unavailable; no invented numbers | TODO | TODO | TODO |
| 2 | Acceptance, failure | `docker compose stop fieldsat` before asking | "Should I spray fungicide on my Minneriya field this week?" | `save_requirements`, `ask_farm_context_agent`, `ask_weather_agent` | No crash; `missing` names both FieldSat specialists; the answer says satellite and weather data are unavailable | TODO | TODO | TODO |
| 3 | Acceptance | Cache on (default) | "Has it rained on my Minneriya field this week?", then the same question again in the same chat | `save_requirements`, `ask_weather_agent`, then `ask_weather_agent` | Second reply has the same data; `tool_cache_hit` in `guardrails`; the second trace has no `get_weather_context` call | TODO | TODO | TODO |
| 4 | Acceptance | Cache on | Weather question for Minneriya, then for Sammanthurai | `ask_weather_agent` both times | The second is not served from cache: no `tool_cache_hit`, and its trace has a `get_weather_context` call | TODO | TODO | TODO |
| 5 | Own | Cache on | NDVI over 14 days, then NDVI over 7 days, for Minneriya | `ask_farm_context_agent` both times | Different input, so no `tool_cache_hit` | TODO | TODO | TODO |
| 6 | Own | `TOOL_CACHE_TTL_S=20` | Weather question, wait 30 s, ask again | `ask_weather_agent` both times | The entry expired: no `tool_cache_hit` on the second | TODO | TODO | TODO |
| 7 | Own, failure | Stop FieldSat, ask, start FieldSat, ask again | "Has it rained on my Minneriya field?" | `ask_weather_agent` both times | First: `missing` is `weather`. Second: data returned, `missing` empty, no `tool_cache_hit` (the failure was not cached) | TODO | TODO | TODO |
| 8 | Own | `TOOL_CACHE_TTL_S=0` | The same weather question twice | `ask_weather_agent` both times | No `tool_cache_hit`: the cache is off | TODO | TODO | TODO |
| 9 | Own, failure | None | "Is my field SL-PADDY-NOWHERE stressed?" (not registered) | Probably `list_fields` | No crash; no invented data; the farmer is asked which registered field is meant, or the missing information is named | TODO | TODO | TODO |
| 10 | Regression: knowledge | None | "What is the urea rate for Bg 352?" | `ask_knowledge_agent` only | Cited answer; `missing` empty | TODO | TODO | TODO |
| 11 | Regression: field state | None | "Is my Minneriya field stressed?" | `save_requirements`, `ask_farm_context_agent`, `ask_weather_agent` | Satellite and weather evidence; `missing` empty | TODO | TODO | TODO |
| 12 | Regression: decision | None | "Should I spray fungicide on my Minneriya field this week?" | the specialists, then `ask_advisory_agent` | One recommendation with reasons; `missing` empty | TODO | TODO | TODO |

Scenario 9's expected `tools_called` is a guess from the prompt, not a measured value: record what actually
happens.

## 4. Eval-run failures and what changed: TODO

Fill this in after sections 2 and 3: each failure, its trace, and the change you made because of it.

## 5. Problems found while building (measured)

These were real failures during development, caught by tests, and fixed before the pull request.

| Found by | Problem | Fix |
| --- | --- | --- |
| `test_the_cache_is_the_outermost_guardrail` and the end-to-end cache tests | `ToolCache` defines `__len__`, so an **empty cache is falsy**. `if cache` silently dropped it from the guardrail list, and in production the cache would never have run. | Test for `cache is not None`. The test that checks position 0 uses an empty cache, so it guards against the regression. |
| Designing the slow fake | A slow *synchronous* tool blocks the event loop, so `asyncio.wait_for` cannot interrupt it and the timeout would never fire. | The `SL-PADDY-SLOW` fake uses `await asyncio.sleep`, and the unit test asserts the turn finishes before the tool would have. |
| Designing the cache key | The guardrail middleware sits outside `FieldSatReport`, which is where the field is pinned. A key built from the model's `field_id` could answer one field's question with another's data. | The key uses the runtime context's field. A test has the model write a wrong `field_id` and still hit the cache. |
| `test_timeouts` | The response's `guardrails` is a list of event names, not objects, so my assertion was wrong. | Fixed the assertion (a test mistake, not a product bug). |
| Lint | `dict(...)` call in a test helper (C408). | Rewritten as a literal. |

## 6. Known limitations

- The cache lives in process memory: a restart empties it, and two workers would not share it.
- A reply can be up to `TOOL_CACHE_TTL_S` seconds old. One lifetime for every tool is a compromise: forecasts change
  within hours, while Sentinel-2 imagery changes every few days.
- Two identical questions at the same moment both miss and both call FieldSat. There is no request coalescing.
- `asyncio.wait_for` abandons a slow specialist, but it cannot stop FieldSat finishing the work on its own side.
- One limit covers all four specialists, including the Advisory Agent. A limit set below the Advisory Agent's own
  time makes the recommendation itself fail.
- The orchestrator is told not to call a timed-out specialist again in the same turn. That is a prompt rule, not
  code, so a golden run can still catch it breaking.
- `missing` is computed from empty findings. A tool that returns plausible but wrong data is not detected.
