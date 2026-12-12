# Architecture of the extended AgriVibe

New parts are marked **(Case 4)** and **(Case 5)**. Everything else is the baseline.

![Architecture of the extended AgriVibe](architecture.png)

The same diagram as Mermaid source (GitHub renders it):

```mermaid
flowchart LR
    farmer([Farmer]) --> fe["Gradio frontend<br/>(only public port, 7860)"]
    fe -- "HTTP /chat" --> api

    subgraph compose["Docker Compose network (private)"]
        direction LR
        subgraph be["Backend (FastAPI)"]
            api["/chat · /memory/{user_id} (Case 4)"] --> guards["Guardrails<br/>moderation · PII · call limits"]
            guards --> askfirst{"Ask First (Case 5)<br/>reader model → rules in code"}
            askfirst -- "detail missing:<br/>status needs_clarification" --> api
            askfirst -- "enough to go" --> orch["Orchestrator agent<br/>+ saved facts in prompt (Case 4)"]
            orch --> tools["save_requirements<br/>remember_farmer_facts (Case 4)<br/>list_fields"]
            orch --> weather["Weather Agent"]
            orch --> farm["Farm Context Agent"]
            orch --> know["Agri Knowledge Agent<br/>(FieldOracle)"]
            orch --> adv["Advisory Agent"]
        end
        pg[("Postgres (Case 4)<br/>store: farmer facts<br/>checkpointer: conversations")]
        fieldsat["FieldSat MCP server"]
    end

    tools -- "facts (only if stated)" --> pg
    orch <-- "thread state" --> pg
    askfirst -. "saved field?" .-> pg
    weather -- MCP --> fieldsat
    farm -- MCP --> fieldsat
    fieldsat --> meteo["Open-Meteo"]
    fieldsat --> s2["Copernicus Sentinel-2"]
    know -- "search + rerank" --> pinecone[("Pinecone")]
    be -. traces .-> langfuse["Langfuse"]
```

## One turn, step by step

1. **Guardrails** (baseline): moderation can refuse; phone numbers are redacted.
2. **Ask First** (Case 5): a small structured call reads the question type, field and problem. Code compares that with `NEEDS`, this thread's requirements and the farmer's saved field (Case 4). If something is missing, the turn ends with one question. No specialist runs, and the question is saved in the thread state.
3. **Orchestrator** (baseline routing, unchanged): the system prompt now ends with the farmer's saved facts. It calls `remember_farmer_facts` when the farmer states a fact, and code checks the quote before anything is written.
4. **Specialists** (baseline): they read `requirements`, write `findings`, and the Advisory Agent answers decisions.
5. **Response**: `answer`, `status`, `tools_called`, `requirements`, `findings`, `guardrails`, `memory_updates`, `trace_id`.

## What happens when a service goes down

| Down | Effect |
|---|---|
| Postgres | The backend does not start (like FieldSat, it is required when `DATABASE_URL` is set). Compose waits for Postgres's health check before starting the backend. Data is safe in the `pgdata` volume. |
| FieldSat | Baseline behaviour: the backend refuses to start. If it fails mid-run, the specialist's finding says it failed, and the answer says what is missing. |
| OpenAI (reader call) | Ask First fails open: the guardrail event is `clarify_unavailable` and the orchestrator answers as in the baseline. |
| Backend restart | Facts, conversations and paused clarification questions are all in Postgres and continue. |
