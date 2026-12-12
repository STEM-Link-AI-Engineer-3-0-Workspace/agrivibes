# Extension design note

This fork adds two extension cases to AgriVibe:

- **Case 4, Memory with Manners** (medium): farmer facts that survive restarts, update, and can be deleted.
- **Case 5, Ask First** (gentler): one short clarifying question when an important detail is missing.

The two cases are designed to work together. Case 4 decides **what AgriVibe knows** about a farmer. Case 5 decides **whether that is enough** to start the specialists. A field the farmer saved through Case 4 is never asked for by Case 5.

---

## Case 4: Memory with Manners

### Problem

In the baseline, the orchestrator's store and checkpointer are `InMemoryStore` and `InMemorySaver`. Every farmer is forgotten when the backend restarts, which is also why it must run as a single worker. The only remembered fact (the field) was written as a side effect of `save_requirements`. Nothing could update it deliberately, nothing could delete it, and it held only the field.

### Design

| Concern | Where | What it does |
|---|---|---|
| Storage | `db/persistence.py`, `compose.yaml` | `open_memory(DATABASE_URL)` opens one psycopg pool and builds LangGraph's `AsyncPostgresStore` (farmer facts) and `AsyncPostgresSaver` (conversations) on it. `setup()` creates or migrates the tables on every start. With no `DATABASE_URL`, it falls back to the in-memory classes, so tests and laptops need no database. A `postgres:17-alpine` service with a named volume runs in Compose and is not published. |
| What is saved | `agents/orchestrator/memory.py` | One profile per farmer under `("farmers", user_id)`, key `profile`: `field_id`, `variety`, `sowing_date`. Every key is optional. |
| Saving only stated facts | `tools.py`: `remember_farmer_facts`, `facts.py` | The model proposes facts. Code then checks deterministically that each one is in the farmer's **latest message**: a place word of the field, the variety ignoring spacing, the day and month of the date. Anything else is rejected, recorded as the guardrail event `memory_rejected`, and the orchestrator is told to ask instead. |
| Dates | `facts.py`: `parse_date` | The model passes the date as the farmer wrote it ("10 October", "10th Oct", "10/10"). **Code** turns it into an ISO date and adds the year: this year in Sri Lanka time, or last year if that day is still ahead. The model never chooses a year. |
| New replaces old | `remember_farmer_facts` → `memory_updates` state → `ChatService.mention_updates` | A different value overwrites the old one. The change ("field: A → B") goes into the turn's state and the `/chat` response. If the model's answer does not mention the new value, a one-line note is appended, so the farmer is always told. |
| Reuse, for that farmer only | `remember_the_farm` (async dynamic prompt) | Before every orchestrator model call, it reads the farmer's profile and adds it to the system prompt. The namespace is keyed by `user_id`, so another farmer never sees it. |
| Delete | `DELETE /memory/{user_id}`, `service/memory.py` | Deletes the profile and every conversation of that farmer. `ChatService` records each thread under `("threads", user_id)` so it can be found and deleted. `GET /memory/{user_id}` shows what is saved. |
| Survives a restart | Postgres store + checkpointer | Both facts and conversations, including a paused Case 5 question, are rows in Postgres. |

### Why Postgres (and not Mem0)

- **Postgres store + checkpointer (chosen).** This is LangGraph's own interface, so the orchestrator code is unchanged: it still receives a `store` and a `checkpointer`. One extra container gives both facts and conversations, and the data stays on our own server. Deletion is exact (we delete keys we know), which is what the delete requirement needs.
- **Mem0 (rejected).** It extracts "memories" from text with an LLM. That is the opposite of "saved only when the farmer states them, never guessed". It also adds another model call, another API key and another place personal data lives, and deleting is harder to prove complete.
- **Redis (rejected).** It would need persistence configured to survive a restart, and LangGraph's Postgres classes are the more common, documented pairing.

### Alternatives considered for "never guessed"

- **Prompt only ("only save what the farmer said").** This is cheap, but nothing stops a model from inferring a variety from the farm records. Rejected as the only control. The prompt still says it, but code enforces it.
- **A second LLM as a checker.** It is more flexible with paraphrases, but it is another non-deterministic call that would itself need evaluating. Rejected for a property this important.
- **String check against the farmer's message (chosen).** It is deterministic, explainable in one sentence and unit-tested. Its limits are listed below.
- **My first version** asked the model for a `quote` (the farmer's words) and checked facts against that quote. The first real-model eval run showed two problems. The model's quote sometimes left out the date, so a stated date was rejected. And the model invented the year (2025 in one run, 2026 in another). Checking against the whole message, and letting code choose the year, fixed both (see `docs/evaluation.md`).

### Trade-offs

- Each turn now does one store read per orchestrator model call (cheap: a primary-key lookup).
- `save_requirements` no longer writes long-term memory. I changed one baseline test (`test_the_farm_is_remembered_in_a_new_conversation`) to script `remember_farmer_facts` instead, because the old behaviour contradicts "saved only when the farmer states them". I also added `remember_farmer_facts` to the `ALLOWED` set in `test_controls.py`, which that test describes as the reviewed step for adding a tool.

### Known limitation

The "stated" check only reads the farmer's **latest** message, and it needs a concrete day and month for dates. "Sown last Monday", or a fact spread over two messages ("I grow BG 300." … "On my Minneriya field."), is not saved. The orchestrator then asks again. This is a deliberate choice: wrongly forgetting is safer than wrongly remembering.

In lesson2 mode, the Gradio frontend sends the same `user_id` (`farmer-001`) for every visitor. So on the deployed demo, everyone using the web page shares one memory. The API (`/docs`) is used to demonstrate separate farmers (`farmer-101`, `farmer-102`).

---

## Case 5: Ask First

### Problem

"Should I spray?" from a new farmer made AgriVibe guess a field or run every specialist on almost nothing. Tokens and two minutes were wasted on an answer that could not be grounded.

### Design

The new middleware is `AskFirst` (`agents/orchestrator/clarify.py`). It runs in `before_agent`, after the baseline guardrails and **before the orchestrator's first model call**. When a detail is missing, it ends the turn with one question (`jump_to: "end"`). No specialist runs, and the orchestrator's model doesn't run either.

1. **Read (model).** `with_structured_output(Reading)` returns `question_type` (decision / field_state / knowledge / other), the `field` the farmer named and the `problem`. When the farmer is replying to our question, the reader gets the original message and the reply together. Phone numbers are redacted before it is sent.
2. **Decide (code).**

   ```python
   NEEDS = {"decision": ("field", "problem"), "field_state": ("field",), "knowledge": (), "other": ()}
   ```

   The field counts as known if the farmer named it, if it is in this thread's `requirements`, or if it is in the farmer's **saved profile from Case 4**. The first missing detail becomes the question:

   - *"Which field is this about?"*
   - *"What problem are you seeing on the field, or what is the work for?"*
3. **State.** The pending question (`clarification`: original message, known field and problem, questions asked) is part of the thread's checkpointed state. A reply on the same `thread_id` continues from it, so known details are never re-asked. With Postgres, a paused conversation survives a restart, which is the Case 5 stretch.
4. **At most two questions in a row.** After two, AskFirst lets the orchestrator answer with what it has (as in the baseline) and records `clarification_limit`.
5. **API.** `/chat` returns `status: "needs_clarification"` and the question as `answer` (and the `thread_id`), or `status: "answered"`. The status is derived from the turn (`waiting_for_reply`), not stored, so a refusal can never report a stale status.

### Routing: what changed and what did not

The orchestrator's routing rules (knowledge → Knowledge only, field state → Farm Context + Weather, decision → all three then Advisory) are **unchanged**. AskFirst is a gate in front of them. It either stops the turn with a question or lets the orchestrator route exactly as before. The orchestrator prompt gained one sentence: use the farmer's answers to a clarifying question and do not ask again.

### Alternatives considered

- **Let the orchestrator ask (prompt only).** The baseline already says "ask them to choose". This was rejected because it needs the orchestrator's model call first, and nothing stops it from also calling specialists in the same turn. It also can't guarantee a status field or the two-question limit.
- **Keyword rules only (no model).** These are deterministic and free, but "Should I put fertiliser?" vs "What is the fertiliser rate?" needs language understanding. Rejected. The model reads, and code decides.
- **One combined LLM call that decides and phrases the question.** This was rejected because the decision would no longer be testable, and the model could argue itself out of the rules.

### Trade-offs

- One extra small model call per message (the reader). `ASK_FIRST=false` switches it off.
- If the reader fails, AskFirst **fails open**: it records `clarify_unavailable` and the orchestrator answers as in the baseline. A broken classifier should not block every farmer.

### Known limitation

The question type comes from a model, so it can be wrong. For example, "When is my top dressing due?" could be read as a decision instead of knowledge. The golden set tracks this. If the farmer answers a clarifying question with a brand-new question, the reader combines both, and the original question type usually wins.

---

## How the two cases meet the baseline

- **Guardrails.** Moderation and PII redaction run before AskFirst. A refused message never becomes a clarification. Memory writes that fail the "stated" check are recorded as guardrail events (`memory_rejected`), as are `clarification_asked`, `clarification_limit` and `clarify_unavailable`, so they appear as Langfuse scores like the baseline guardrails.
- **Call limits.** Unchanged. A clarification turn makes 0 orchestrator model calls.
- **Eval gate.** Golden items can now carry `history` (earlier messages on the same thread), `profile` (a returning farmer's saved facts), `status` and `memory` (facts that must, or must not, be saved). These are checked deterministically before the judge. Baseline items are unchanged.
- **Central memory per turn.** `requirements` (per thread) and `findings` (per message) work as before. `memory_updates` is a new per-message key, cleared like `findings`. `clarification` is a new per-thread key. The profile in the store is the only cross-thread memory.
