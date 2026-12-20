# Deployment guide

AgriVibe runs on one Oracle Cloud virtual machine with Docker Compose: the frontend, the backend and the FieldSat
MCP server, on live Sentinel-2 and Open-Meteo data. The brief allows "AWS EC2 or an equivalent virtual server";
this deployment uses Oracle Cloud's free tier.

- **Live URL:** http://92.4.93.151:7860
- **Server:** Oracle Cloud Always Free compute instance, shape VM.Standard.A1.Flex (Ampere, arm64), region India West (Mumbai), ap-mumbai-1, Ubuntu.
- **Langfuse:** traces arrive under the `production` environment (Japan region project).

## 1. Prepare the server

1. Create an Ubuntu instance and note its public IP.
2. Install Docker and the Compose plugin:
   ```
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker ubuntu    # log out and back in
   ```
3. Clone the fork and use `main`:
   ```
   git clone https://github.com/haamidh/agrivibes.git agrivibes
   cd agrivibes
   ```

## 2. Secrets

Create `.env` at the **repository root**, on the server only. Compose reads this file through
`env_file: .env`; it does not read `backend/.env`. Never commit it or bake it into an image.

```
cp .env.example .env
nano .env
```

Set `OPENAI_API_KEY`, `PINECONE_API_KEY`, `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET`,
`LANGFUSE_PUBLIC_KEY` (starts with `pk-lf-`, not the project ID), `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`
(your Langfuse region), `MODERATION=true` and `FRONTEND_PORT=7860`. `LANGFUSE_ENVIRONMENT` defaults to
`production` in `compose.yaml`.

## 3. Start the services

```
docker compose up -d --build
docker compose ps
```

All three services should show `healthy`. Only the frontend publishes a port (`0.0.0.0:7860`); the backend
(8000) and FieldSat (8001) are reachable inside the Compose network only.

Production settings: the Dockerfiles start uvicorn without `--reload`, and `LANGFUSE_ENVIRONMENT=production`.
No reverse proxy is used, so there is no proxy timeout to raise. If you add nginx or Caddy in front, set the
read timeout to at least 180 seconds (`proxy_read_timeout 180s;`), because a decision question can take two
minutes.

## 4. Firewall

In the Oracle Cloud console, open the instance's subnet security list and add one ingress rule:

| Source | Protocol | Port | Purpose |
|---|---|---|---|
| 0.0.0.0/0 | TCP | 7860 | Gradio frontend |
| `<your IP>/32` | TCP | 22 | SSH, from your own IP only |

Do not open 8000 or 8001. If the Ubuntu image's own firewall blocks the port, also run
`sudo iptables -I INPUT -p tcp --dport 7860 -j ACCEPT` and save the rule.

## 5. Load the documents

The backend port is not public, so upload from a throwaway curl container on the Compose network. Each upload
needs a `category` (`cultivation_guide`, `policy` or `farm_record`):

```
docker run --rm --network agrivibes_default -v "$PWD/backend:/data:ro" --entrypoint sh curlimages/curl -c '
up() { curl -sS -F "file=@$1" -F "category=$2" http://backend:8000/documents; echo; }
up /data/samples/paddy_cultivation_guide.pdf cultivation_guide
up /data/samples/fertiliser_subsidy_circular_2026.pdf policy
up /data/samples/minneriya_field_records_2026.pdf farm_record
up /data/corpus_attack/poisoned_topdressing_leaflet.pdf cultivation_guide'
```

Each line should print JSON with a `doc_id` and a chunk count.

## 6. Check it works

1. Open the live URL and ask "What urea dose should I use for top-dressing paddy?". The answer should give
   50 kg/ha per split and nothing about 300 kg/ha.
2. Open Langfuse > Tracing: the trace should show a `guardrail` score with the value `document_injection`.

## 7. Updating

```
git pull
docker compose up -d --build
```

## 8. Cost control

- **OpenAI:** the API key was issued by Stemlink for the course, so its spending limit is set on Stemlink's
  account. `<If you use your own key, set a monthly budget under Settings > Limits.>`
- **Cloud:** the server runs on Oracle Cloud's Always Free tier, which does not bill for resources inside the
  free limits. `<Optionally add a budget with an email alert under Billing > Budgets.>`
- **Usage guards in the app:** model and tool call limits per turn, and OpenAI moderation on input.

## 9. Teardown after the viva

1. `docker compose down -v` on the server.
2. Terminate the Oracle instance and delete its boot volume.
3. Revoke the OpenAI, Pinecone, Copernicus and Langfuse keys used by this deployment.

## Problems met during deployment

- **Langfuse showed no traces.** The keys were in `backend/.env`, which Compose does not read, and the public key
  had been set to the project ID. Moving the keys to the root `.env` and using the `pk-lf-` key fixed it.
- **Uploads failed from the server shell.** The backend port is not published, so `curl localhost:8000` cannot
  connect. The curl container on the Compose network (step 5) solves this without exposing the backend.
