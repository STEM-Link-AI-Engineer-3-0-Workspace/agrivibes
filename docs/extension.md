# AgriVibe Extension - Design Note (Case 2 & Case 3)

## Cases Implemented
- Case 2 (Resilience): SPECIALIST_TIMEOUT_S, partial evidence with missing reporting (no guessed rates), and ReadOnlyToolCache (TOOL_CACHE_TTL_S) that never caches failed calls.
- Case 3 (Safety): direct prompt override/leak blocking without breaking normal queries, Sri Lankan NIC and phone redaction across outputs/logs/Langfuse traces, and ToolOutputFence on FieldOracle passages with logging and guardrail event recording.

## Integration Points
- Config: backend/src/agrivibe/config.py
- Cache: backend/src/agrivibe/core/tool_cache.py
- Guardrails & Tracing: backend/src/agrivibe/core/guardrails.py, backend/src/agrivibe/core/tracing.py, backend/src/agrivibe/agents/fieldoracle/tools.py
- Attack Sample: backend/corpus_attack/poisoned_urea_guide.pdf

## Trade-Offs, Limitation & Uncaught Attack
- Never caching failures keeps data fresh after outages, at the cost of retrying later.
- Targeted override checks avoid blocking normal farming questions.
- Limitation: In-memory state resets on restart, and uncached tiktoken DNS lookups can fail in restricted networks.
- Attack not caught by guards: Paraphrased indirect prompt injection without explicit override/system keywords, or novel unformatted PII patterns.
