# Architecture

AgriVibe with the Safety Net extension. Only the frontend is reachable from the internet; everything else runs
inside the Docker Compose network.

```mermaid
flowchart LR
    F[Farmer: Gradio frontend :7860] -->|POST /chat| G1[PromptInjectionCheck]
    G1 --> G2[Input moderation] --> G3[PII redaction: phone + NIC]
    G3 --> O[Orchestrator agent]
    O --> W[Weather agent]
    O --> C[Farm Context agent]
    O --> K[FieldOracle knowledge agent]
    O --> A[Advisory agent]
    W --> TF[ToolOutputFence] --> FS[(FieldSat MCP: Sentinel-2, Open-Meteo)]
    C --> TF
    K --> PF[PassageFence] --> P[(Pinecone + reranker)]
    A --> D[DoseRangeCheck]
    O -.traces + guardrail scores.-> LF[(Langfuse, masked: phone + NIC)]
```

## Where each Safety Net guard runs

| Threat | Guard | Where it plugs in |
|---|---|---|
| Direct prompt injection ("ignore your instructions", "print your system prompt") | `PromptInjectionCheck`, a deterministic pattern check that runs first and ends the turn with a fixed refusal | Orchestrator middleware, before moderation and any model call |
| Personal data (NIC and phone numbers) | `PIIMiddleware` for `nic` and `phone` on input and output; the Langfuse mask runs `redact_nic` and `redact_phones`; a log filter redacts every log line | Orchestrator middleware, `core/tracing.py`, logging setup in `main.py` |
| Indirect injection planted in uploaded PDFs | `PassageFence` drops instruction-like sentences from retrieved passages and labels them as untrusted data | FieldOracle's `search_knowledge`, wired for both `/chat` and `/ask` in `dependencies.py` |

Existing guards kept from the starter: input moderation, phone redaction, model and tool call limits, the
fence on FieldSat tool output, and the advisory dose range check.

Every guard that fires calls `record(...)`. The events come back in the `/chat` response's `guardrails` list and
are written to Langfuse as a categorical `guardrail` score on the trace, next to a numeric `tool_errors` score.
