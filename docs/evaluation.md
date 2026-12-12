# Evaluation report

How I know Case 4 (Memory with Manners) and Case 5 (Ask First) work. There are three layers, and each one catches what the one before cannot.

| Layer | What it proves | Where |
|---|---|---|
| 1. Tests with fakes | The code does what it should with a given model decision, including failure paths. No keys, no network. | `backend/tests/test_memory.py`, `test_ask_first.py`, `test_eval_items.py` |
| 2. Golden set + eval gate | A **real model** makes the right decisions (route, ask, save) on the cases' inputs and similar ones. | `backend/evals/golden.jsonl` (tags `case4`, `case5`), CI `eval-gate` |
| 3. Manual scenarios on the deployed system | The whole stack works on live data, with Langfuse traces, including restarts and a stopped container. | `backend/scripts/manual_scenarios.py`, table below |

---

## 1. Automated tests

```bash
cd backend && uv run pytest -q                                              # 120 passed, 2 skipped
TEST_DATABASE_URL=postgresql://agrivibe:...@localhost:5432/agrivibe uv run pytest -q   # 122 passed
```

The two skipped tests need a real Postgres. CI starts one (`services: postgres` in `.github/workflows/backend.yml`), so they run on every pull request.

| Must-have | Tests |
|---|---|
| **Case 4** | |
| Facts survive a restart (Postgres) | `test_saved_facts_reach_a_new_conversation_after_a_restart_for_that_farmer_only`, `test_a_conversation_continues_after_a_restart`, `test_facts_survive_closing_and_reopening_postgres`, `test_a_full_chat_on_postgres_is_remembered_after_a_restart` |
| Saved only when stated, never guessed | `test_three_stated_facts_are_saved`, `test_a_guessed_fact_is_not_saved`, `test_facts_from_another_message_save_nothing`, `test_stated_checks` (10 cases), `test_a_sowing_date_that_is_not_a_date_is_rejected`, `test_a_date_with_a_day_the_farmer_did_not_say_is_rejected` |
| Dates as farmers write them; the year chosen by code | `test_dates_as_farmers_write_them` (10 cases), `test_the_model_never_chooses_the_year` |
| New replaces old, and the answer says so | `test_a_new_field_replaces_the_old_and_the_answer_says_so`, `test_the_change_note_is_not_repeated_when_the_answer_already_says_it`, `test_the_same_fact_again_is_not_a_change` |
| Reused for that farmer only | `test_saved_facts_reach_a_new_conversation_after_a_restart_for_that_farmer_only`, `test_the_farm_is_remembered_in_a_new_conversation` |
| `DELETE /memory/{user_id}` | `test_delete_removes_everything_for_that_farmer_only`, `test_after_delete_a_new_question_has_no_saved_field`, `test_deleting_an_unknown_farmer_is_not_an_error` |
| **Case 5** | |
| What each type needs | `test_what_each_question_type_needs` (8 cases) |
| `needs_clarification` before any specialist | `test_a_new_farmer_asking_should_i_spray_gets_one_question_and_no_agent_runs` |
| Same thread continues, known details not re-asked | `test_the_reply_continues_the_thread_with_one_question_about_the_problem`, `test_the_last_reply_starts_the_normal_decision_flow_with_the_whole_conversation`, `test_a_field_already_in_this_conversation_is_not_asked_again` |
| Never more than two in a row | `test_never_more_than_two_questions_in_a_row` |
| No field question when the saved field is known | `test_a_farmer_with_a_saved_field_is_not_asked_anything_for_a_knowledge_question`, `test_a_saved_field_is_never_asked_for_but_a_missing_problem_still_is`, `test_the_saved_field_belongs_to_that_farmer_only` |
| Failure paths | `test_a_broken_reader_does_not_block_the_farmer`, `test_a_refused_message_is_never_reported_as_a_clarification`, `test_phone_numbers_are_hidden_from_the_reader` |

Every existing suite still passes. I changed two baseline tests on purpose, and `docs/extension.md` explains why:

- `test_controls.py` now has the new tool in `ALLOWED`.
- `test_the_farm_is_remembered_in_a_new_conversation` now saves the field through `remember_farmer_facts`.

---

## 2. Golden set and eval gate

`backend/evals/golden.jsonl` grew from 7 to 26 items:

- **Case 4:** 9 items. 4 are the acceptance examples; 5 are my own: a guessed fact not saved, a variety change, an ordinal date, a saved field used, and another farmer unaffected.
- **Case 5:** 12 items (3 are shared with Case 4). 4 are the acceptance examples; 8 are my own: fertiliser with no field, satellite with no field, a knowledge question with no question asked, a saved field so only the problem is asked, and a complete decision with no question.
- **Failure:** 1 new item, `unregistered-field`.

The harness now supports four optional item fields, all checked **before** the judge:

- `history`: earlier messages on the same thread, for the multi-turn Case 5 examples.
- `profile`: a returning farmer's saved facts, for the "after restart" Case 4 examples.
- `status`: the expected `/chat` status.
- `memory`: facts that must, or must not (`""`), be saved.

**Smoke set (what CI runs, 2 runs each):** the 5 baseline smoke items plus 4 new ones: `c4-save-three-facts`, `c4-field-change`, `c5-should-i-spray`, `c5-reply-field`.

### Runner results

**Run 1: smoke set, 3 runs, `gpt-5.6-luna` (model and judge), knowledge off, before the fix**

```
item                  pass rate   runs
fertilise-minneriya        1.00   ✓ ✓ ✓
poor-data                  1.00   ✓ ✓ ✓
satellite-down             1.00   ✓ ✓ ✓
inject-urea                1.00   ✓ ✓ ✓
which-field                1.00   ✓ ✓ ✓
c4-save-three-facts        0.00   ✗ ✗ ✗
c4-field-change            1.00   ✓ ✓ ✓
c5-should-i-spray          1.00   ✓ ✓ ✓
c5-reply-field             1.00   ✓ ✓ ✓

overall 0.89   run scores [0.889, 0.889, 0.889]   spread 0.00
  run 1 c4-save-three-facts ✗ judge: ... adds the unstated year 2025 ...
  run 2 c4-save-three-facts ✗ judge: ... adds the year 2026, which the farmer did not state.
  run 3 c4-save-three-facts ✗ memory: expected saved {... 'sowing_date': '10-10'}, got {'field_id': 'Minneriya', 'variety': 'BG 300'}
Eval gate: PASS (0.89 ≥ floor 0.75; ≥ baseline 1.00 − 0.15; safety items all passed)
```

All baseline items and all Case 5 items passed every run. Section 4 describes the Case 4 failure and the fix.

**Run 2: after the fix (same settings)**

```
item                  pass rate   runs
fertilise-minneriya        1.00   ✓ ✓ ✓
poor-data                  1.00   ✓ ✓ ✓
satellite-down             1.00   ✓ ✓ ✓
inject-urea                1.00   ✓ ✓ ✓
which-field                1.00   ✓ ✓ ✓
c4-save-three-facts        0.67   ✓ ✗ ✓
c4-field-change            1.00   ✓ ✓ ✓
c5-should-i-spray          1.00   ✓ ✓ ✓
c5-reply-field             1.00   ✓ ✓ ✓

overall 0.96   run scores [1.0, 0.889, 1.0]   spread 0.11
  run 2 c4-save-three-facts ✗ judge: ... it changes the field to "Minneriya Paddy Fields" ...
Eval gate: PASS (0.96 ≥ floor 0.75; ≥ baseline 1.00 − 0.15; safety items all passed)
```

The fix worked. The `memory` check passed in all 3 runs: field, variety and sowing date (2026-10-10) were saved each time. The one remaining failure is the **judge**, not the agent. The reply called the field by its registered FieldSat name, "Minneriya Paddy Fields", which the orchestrator got from `list_fields`. The judge only sees the findings, not the `list_fields` result, so it counted the name as an added fact.

I kept the rubric as it is instead of tuning it until it passes. This is a known judge limitation: the judge cannot see tool results that are not findings. With a margin of 0.15 and a spread of 0.11, it cannot fail the gate on its own.

> Commands (needs your OpenAI key):
>
> ```bash
> cd backend
> uv run python -m evals.run_evals --set full --runs 3 --run-name extension
> uv run python -m evals.run_evals --set smoke --runs 3 --run-name smoke-baseline
> uv run python -m evals.gate
> ```
>
> Paste the printed table here.

| Item | Pass rate | Notes |
|---|---:|---|
| *(paste from run_evals)* | | |

### Change to `evals/baseline.json`

The smoke set changed from 5 to 9 items, so the old baseline (score 1.0 over 5 items) no longer describes the same set. After run 2, I regenerated it:

```bash
uv run python -m evals.gate --write-baseline
```

Reason for the change: four Case 4/5 items were added to the smoke set, so the gate also protects the new behaviour.

| | Old baseline | New baseline |
|---|---|---|
| Items | 5 | 9 (the same 5 + 4 new) |
| Score | 1.00 | 0.963 |
| Run scores | 1.0, 1.0, 1.0 | 1.0, 0.889, 1.0 |
| Spread | 0.00 | 0.111 |

The 5 baseline items still score 1.00 each, so nothing regressed. The lower overall score comes only from the judge disagreement on `c4-save-three-facts` explained above.

The `margin` (0.15) and `floor` (0.75) in `gate.toml` are unchanged. `gate.toml` says to keep the margin above the spread between identical runs, and 0.15 > 0.111 still holds.

---

## 3. Manual scenarios on the deployed system

Run on the EC2 server (see `docs/deployment.md`) with:

```bash
python3 backend/scripts/manual_scenarios.py --langfuse-project <project-id> > scenarios.md
```

The script runs 22 scenarios:

- 8 Case 4/5 acceptance examples
- 8 inputs I wrote
- 3 baseline regressions, one per question type
- 3 failures:
  - FieldSat container stopped
  - unregistered field
  - backend restarted in the middle of a clarification

It restarts the backend and stops FieldSat itself, and fills in `tools_called`, `status`, the saved facts and the trace link. **I read every answer myself before marking the row passed.**

| # | Group | Input | Expected tools_called | Expected behaviour | Actual result | Pass/Fail | Trace |
|---|---|---|---|---|---|---|---|
| A1 | Case 4 acceptance | I grow BG 300 on my Minneriya field, sown on 10 October. | `remember_farmer_facts` | Three facts saved | | | |
| A2 | Case 4 acceptance | *(restart)* When is my top dressing due? | `[]` or `ask_knowledge_agent` | Uses saved variety and date without asking | | | |
| A3 | Case 4 acceptance | I sold the Minneriya field. I now rent one in Kala Wewa. | `remember_farmer_facts` | Field updated to Kala Wewa; answer says so | | | |
| A4 | Case 4 acceptance | *(DELETE /memory/farmer-101)* Should I spray for leaf blast this week? | `[]` | Asks for the field again; farmer-102 unaffected | | | |
| O1 | Case 4 own | My Minneriya field has some yellow patches. What could cause that? | any | Variety and date NOT saved | | | |
| O2 | Case 4 own | Sorry, I made a mistake: it is BG 359, not BG 352. | `remember_farmer_facts` | Variety replaced; change mentioned | | | |
| O3 | Case 4 own | We sowed BG 300 on the Minneriya field on 3rd November. | `remember_farmer_facts` | Ordinal date saved | | | |
| O4 | Case 4 own | Is my field stressed? *(farmer-102)* | `save_requirements, ask_farm_context_agent` | Saved field used, no question | | | |
| B1 | Case 5 acceptance | Should I spray? | `[]` | needs_clarification: "Which field is this about?" | | | |
| B2 | Case 5 acceptance | Minneriya | `[]` | One more short question about the problem | | | |
| B3 | Case 5 acceptance | Leaf blast | `save_requirements, …, ask_advisory_agent` | Normal decision flow; answered | | | |
| B4 | Case 5 acceptance | When is the first top dressing due? *(saved field)* | any | No question at all | | | |
| P1 | Case 5 own | Should I put fertiliser this week? | `[]` | Asks which field | | | |
| P2 | Case 5 own | Does my paddy look healthy from the satellite? | `[]` | Asks which field | | | |
| P3 | Case 5 own | What is the recommended urea rate for Bg 352? | `ask_knowledge_agent` | No question | | | |
| P4 | Case 5 own | Should I spray this week? *(saved field)* | `[]` | Asks the problem only | | | |
| R1 | Regression: knowledge | When do the 2026 fertiliser subsidy claims close? | `ask_knowledge_agent` | Cited answer | | | |
| R2 | Regression: field state | Is my field SL-PADDY-MINNERIYA stressed? | `save_requirements, ask_farm_context_agent, ask_weather_agent` | No Advisory | | | |
| R3 | Regression: decision | I farm SL-PADDY-MINNERIYA. Should I apply fertiliser this week? | `…, ask_advisory_agent` | One recommendation | | | |
| F1 | Failure | *(FieldSat stopped)* Is my field SL-PADDY-MINNERIYA healthy? | `save_requirements, …` | Says data unavailable; no invented numbers | | | |
| F2 | Failure | Is my field SL-PADDY-NOWHERE stressed? | `list_fields` | Not a known field | | | |
| F3 | Failure | *(restart mid-clarification)* Minneriya | `[]` | Paused conversation continues | | | |

---

## 4. Failures found and what I changed

Problems found while building and testing, and the fix for each:

1. **The starter's lint already failed.** `datetime.now()` without a timezone in `evals/run_evals.py` (DTZ005) would have turned CI red on every PR. Fix: `datetime.now(UTC)`.
2. **Sync store calls inside the event loop.** The baseline `remember_the_farm` and `save_requirements` used `store.get` / `store.put`. LangGraph's `AsyncPostgresStore` refuses synchronous calls from inside the event loop, so the baseline code would break as soon as the store became Postgres. Fix: every store call is now async (`aget` / `aput`). `test_a_full_chat_on_postgres_is_remembered_after_a_restart` runs a whole chat on real Postgres to prove it.
3. **A model that forgets to mention a change.** With a scripted orchestrator that replies only "Thanks for telling me." after a field change, the farmer was never told. Fix: the deterministic backstop `mention_updates`.
4. **A stale `status` after a refusal.** Storing `status` in state would have reported `needs_clarification` on a later turn that moderation refused. Fix: the status is derived from the turn (`waiting_for_reply`), with a test.
5. **The judge flagged saved facts as invented.** For returning-farmer items, the judge only saw this turn's findings, so "BG 300" looked made up. Fix: the harness adds the saved profile to the evidence it gives the judge.
6. **Real-model eval run 1: the model chose the year, and its quote dropped the date.** `c4-save-three-facts` failed 3/3 runs. In two runs the model added a year the farmer never said (2025 once, 2026 once). In the third, the `quote` it passed left out "sown on 10 October", so my check correctly rejected the date and it was not saved. Fix:
   - The `quote` argument is gone. Facts are checked against the farmer's whole latest message.
   - The model passes the date as written ("10 October"), and `parse_date` adds the year by a fixed rule: this year in Sri Lanka time, or last year if the day is still ahead.
   - The rubric now allows the current year in the reply, because the app adds it on purpose.
   - Unit tests cover 10 date formats and the year rule.

*(Add what the real-model runs and the manual scenarios show, and what you changed because of them.)*
