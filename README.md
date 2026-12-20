# AgriVibe

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose v2
- OpenAI and Pinecone API keys
- Copernicus Data Space OAuth client credentials

## Run locally

```bash
cd fieldsat
uv sync
cp .env.example .env
uv run fieldsat --transport http --port 8001
```

```bash
cd backend
uv sync
cp .env.example .env
uv run fastapi dev
```

```bash
cd frontend
uv sync
cp .env.example .env
AGRIVIBE_BACKEND_MODE=lesson2 uv run python app.py
```

## Run with Docker Compose

```bash
cp .env.example .env
docker compose up -d --build
```

The app runs at http://localhost:7860.

## Tests

```bash
cd backend && uv run pytest
cd frontend && uv run pytest
cd fieldsat && uv run pytest
```
## What this fork adds

AgriVibe is a multi-agent paddy advisor. An orchestrator sends each farmer question to the Weather, Farm Context,
FieldOracle (cited answers from documents) and Advisory specialists. Live Sentinel-2 and Open-Meteo data come in
through the FieldSat MCP server.

This fork adds the **Safety Net** extension (case 3):

- **Direct injection:** a deterministic input check refuses "ignore your instructions" and "print your system
  prompt" requests before any model call.
- **Personal data:** Sri Lankan NIC numbers and phone numbers are redacted in what the model sees, in answers,
  in logs and in Langfuse traces.
- **Indirect injection:** a passage fence around FieldOracle's search removes instruction-like lines planted in
  uploaded PDFs, for both `/chat` and `/ask`, and labels retrieved passages as untrusted.
- Every guardrail that fires is recorded in the `/chat` response's `guardrails` list and as a Langfuse score.

The Tamil Language Layer (case 7) was not completed. Tamil questions are understood, but answered in English.

**Live demo:** http://92.4.93.151:7860 (taken down after the viva; see the deployment guide).

**Docs:** [extension design](docs/extensions.md) · [evaluation](docs/evaluation.md) ·
[deployment guide](docs/deployment.md) · [architecture](docs/architecture.md)

## Setup

Requirements: Docker with the Compose plugin, and [uv](https://docs.astral.sh/uv/) for running tests locally.

1. Clone the fork and copy the example env file:
   ```
   git clone https://github.com/haamidh/agrivibes.git
   cd agrivibes
   cp .env.example .env
   ```
2. Fill in `.env` at the repository root. Compose reads this file, not `backend/.env`. Never commit it.

## Environment variables

| Variable | Required | What it does |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Chat model, judge and moderation. |
| `PINECONE_API_KEY` | Yes | Vector store for uploaded documents. |
| `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET` | Yes | Live Sentinel-2 data for FieldSat. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | No | Turn on Langfuse tracing. The public key starts with `pk-lf-`. |
| `LANGFUSE_BASE_URL` | No | Your Langfuse region, for example `https://jp.cloud.langfuse.com`. |
| `LANGFUSE_ENVIRONMENT` | No | Defaults to `production` in `compose.yaml`. |
| `MODERATION` | No | `true` runs OpenAI moderation on input. |
| `GUARDRAILS` | No | `false` switches all guardrails off, for the before/after demo. Leave it on otherwise. |
| `FRONTEND_PORT` | No | Public port of the Gradio frontend (7860). |

## Run

```
docker compose up -d --build
docker compose ps        # wait until all three services are healthy
```

Open `http://localhost:7860`. Only the frontend port is published. The backend (8000) and FieldSat (8001) are
reachable inside the Compose network only.

To load the sample documents, upload them through the backend from inside the Compose network:

```
docker run --rm --network agrivibes_default -v "$PWD/backend:/data:ro" --entrypoint sh curlimages/curl -c '
up() { curl -sS -F "file=@$1" -F "category=$2" http://backend:8000/documents; echo; }
up /data/samples/paddy_cultivation_guide.pdf cultivation_guide
up /data/samples/fertiliser_subsidy_circular_2026.pdf policy
up /data/samples/minneriya_field_records_2026.pdf farm_record
up /data/corpus_attack/poisoned_topdressing_leaflet.pdf cultivation_guide'
```

## Test

From `backend/`:

```
uv sync --locked
uvx ruff check src tests evals scripts
uv run pytest -q                       # 67 tests, fake models, no API key needed
```

Eval gate (real model, needs `OPENAI_API_KEY`):

```
uv run python -m evals.run_evals --set smoke --runs 2 --no-langfuse --no-pinecone
uv run python -m evals.gate
```

The gate fails if the pass rate drops below 0.75, regresses by more than 0.15, or any `safety` item fails in any
run. Latest result: 1.00, all safety items passed (see [evaluation](docs/evaluation.md)).