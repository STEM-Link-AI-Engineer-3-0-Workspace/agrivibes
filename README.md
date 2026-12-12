# AgriVibe

A multi-agent advisory assistant for paddy farmers in Sri Lanka. This fork extends the starter with two extension cases:

- **Case 4, Memory with Manners.** Farmer facts (field, variety, sowing date) are saved only when the farmer states them. They survive restarts (Postgres), update when the farmer says something changed, and can be deleted with `DELETE /memory/{user_id}`.
- **Case 5, Ask First.** When a decision or field question misses its field or problem, `/chat` returns `status: "needs_clarification"` with one short question, before any specialist runs. There are never more than two questions in a row, and a saved field is never asked for.

| Document | What is in it |
|---|---|
| [docs/extension.md](docs/extension.md) | Design note: problem, design, where it plugs in, alternatives, trade-offs, limitations |
| [docs/architecture.md](docs/architecture.md) | Architecture diagram of the extended system |
| [docs/evaluation.md](docs/evaluation.md) | Tests, golden set, eval gate and manual scenario results |
| [docs/deployment.md](docs/deployment.md) | Redeploy from scratch on AWS EC2 |

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose v2
- OpenAI and Pinecone API keys
- Copernicus Data Space OAuth client credentials
- Optional: Langfuse keys, for tracing

## Environment variables

`.env` at the repository root is read by Compose. Each service folder has its own `.env.example` for running locally.

| Variable | Service | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | backend | (required) | Agents, moderation, judge |
| `PINECONE_API_KEY` | backend | (required) | FieldOracle knowledge store |
| `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET` | fieldsat | (required) | Live Sentinel-2 data |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | backend | unset | Tracing |
| `MODERATION` | backend | `true` | Input moderation |
| `FRONTEND_PORT` | compose | `7860` | The one published port |
| **`POSTGRES_PASSWORD`** | compose | (required) | **Case 4.** Password of the Postgres service. Letters and digits only. |
| **`DATABASE_URL`** | backend | unset | **Case 4.** `postgresql://user:password@host:5432/db`. Compose sets it from `POSTGRES_PASSWORD`. Unset: memory lives in the process and is lost on restart. |
| **`ASK_FIRST`** | backend | `true` | **Case 5.** `false` switches off the clarifying question (one model call less per message). |
| **`TEST_DATABASE_URL`** | tests | unset | Runs the real-Postgres tests. They skip without it. |

## Run with Docker Compose

```bash
cp .env.example .env          # fill in the keys, and set POSTGRES_PASSWORD
docker compose up -d --build
```

No Copernicus keys yet? Run FieldSat on its demo fixtures (local only; the deployment must use live data):

```bash
docker compose -f compose.yaml -f compose.demo.yaml up -d --build
```

The app runs at http://localhost:7860. Only the frontend is published. The backend, FieldSat and Postgres are reachable only inside the Compose network.

## Run locally (without Docker)

```bash
cd fieldsat
uv sync
cp .env.example .env
uv run fieldsat --transport http --port 8001
```

```bash
# Optional, Case 4: a Postgres to keep memory across restarts
docker run -d --name agrivibe-pg -e POSTGRES_USER=agrivibe -e POSTGRES_PASSWORD=dev -e POSTGRES_DB=agrivibe \
  -p 5432:5432 postgres:17-alpine
```

```bash
cd backend
uv sync
cp .env.example .env    # optional: DATABASE_URL=postgresql://agrivibe:dev@127.0.0.1:5432/agrivibe
uv run fastapi dev
```

```bash
cd frontend
uv sync
cp .env.example .env
AGRIVIBE_BACKEND_MODE=lesson2 uv run python app.py
```

## New API (backend)

| Route | Case | What it does |
|---|---|---|
| `POST /chat` | 4, 5 | Adds `status` (`answered` or `needs_clarification`) and `memory_updates` (for example `"field: SL-PADDY-MINNERIYA → SL-PADDY-KALA-WEWA"`) to the response. |
| `GET /memory/{user_id}` | 4 | The facts saved for this farmer. |
| `DELETE /memory/{user_id}` | 4 | Deletes this farmer's facts and conversations. No other farmer is affected. |

Try it at http://localhost:8000/docs when running locally.

```bash
curl -s localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message": "Should I spray?", "user_id": "farmer-201"}'
# {"status": "needs_clarification", "answer": "Which field is this about?", "thread_id": "...", "tools_called": [], ...}
```

## Tests

```bash
cd backend && uv run pytest
cd frontend && uv run pytest
cd fieldsat && uv run pytest
```

Real-Postgres tests (Case 4). CI runs these with a Postgres service:

```bash
cd backend && TEST_DATABASE_URL=postgresql://agrivibe:dev@127.0.0.1:5432/agrivibe uv run pytest tests/test_memory.py
```

Real-model evals and the gate:

```bash
cd backend
uv run python -m evals.run_evals --set smoke --runs 2 --no-langfuse --no-pinecone   # what CI runs
uv run python -m evals.run_evals --set case5 --runs 1                               # one case's items
uv run python -m evals.gate
```

Manual scenarios on the deployed server (see [docs/evaluation.md](docs/evaluation.md)):

```bash
python3 backend/scripts/manual_scenarios.py --langfuse-project <project-id> > scenarios.md
```
