# Deployment guide (AWS EC2, Docker Compose)

This guide redeploys the full extended AgriVibe from scratch on one EC2 instance:

- frontend, backend, FieldSat (live data) and Postgres (Case 4), all from this repository's `compose.yaml`
- only the frontend is reachable from the internet

## 1. What you need first

| Item | Where |
|---|---|
| `OPENAI_API_KEY` | OpenAI platform. Set a **monthly spending limit** under Settings → Limits. |
| `PINECONE_API_KEY` | Pinecone (free Starter plan). The `fieldoracle` index with the guides already uploaded. |
| `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET` | Copernicus Data Space → Sentinel Hub dashboard → OAuth clients |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Langfuse project settings |
| An AWS account | With a **budget alert** (Billing → Budgets → e.g. USD 20/month, email at 80%) |

## 2. Launch the instance

1. EC2 → Launch instance:
   - **Ubuntu Server 24.04 LTS**, type **t3.medium** (2 vCPU, 4 GB). The four containers and the image build need about 3 GB.
   - **20 GB gp3** disk.
   - A key pair you keep.
2. Create a **security group** `agrivibe-sg`. Only these inbound rules, nothing else:

   | Type | Port | Source | Why |
   |---|---|---|---|
   | Custom TCP | 7860 | 0.0.0.0/0 | The Gradio frontend, the only public service |
   | SSH | 22 | **My IP** only | Administration |

   The backend (8000), FieldSat (8001) and Postgres (5432) are **not** in the security group, and `compose.yaml` publishes no port for them. They are reachable only inside the Compose network.
3. Optional but recommended: allocate an **Elastic IP** and associate it, so the URL survives a stop/start.

## 3. Install Docker

```bash
ssh -i your-key.pem ubuntu@<ELASTIC_IP>
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu && newgrp docker
docker compose version   # Compose v2
```

## 4. Get the code and the secrets

```bash
git clone https://github.com/<your-username>/agrivibes.git
cd agrivibes
cp .env.example .env
nano .env
```

Fill `.env`. It lives **only on the server**. `.gitignore` excludes it, and the images never contain it (it is passed at runtime through `env_file`).

```dotenv
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=pcsk_...
COPERNICUS_CLIENT_ID=...
COPERNICUS_CLIENT_SECRET=...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
MODERATION=true
FRONTEND_PORT=7860
# Case 4. Letters and digits only. Generate one with: openssl rand -hex 16
POSTGRES_PASSWORD=<random-hex>
```

```bash
chmod 600 .env
```

## 5. Start the stack

```bash
docker compose up -d --build
docker compose ps          # all four services "healthy" / "running"
docker compose logs backend | grep -E "FieldSat tools|Memory:"
#   FieldSat tools: list_fields, get_satellite_analysis, get_weather_context
#   Memory: Postgres
```

The production settings come from `compose.yaml` and the Dockerfiles:

- **No auto-reload.** The backend runs `uvicorn` without `--reload`, with one worker.
- **`LANGFUSE_ENVIRONMENT=production`**, which `compose.yaml` sets for the backend.
- **180-second timeouts.** The frontend waits up to `AGRIVIBE_TIMEOUT=180` seconds per turn, because a decision question can take two minutes. If you put a reverse proxy or load balancer in front, set its timeout to at least 180 s. For nginx:

  ```nginx
  proxy_read_timeout 180s;
  proxy_send_timeout 180s;
  ```
- **Live data.** FieldSat runs without `STEMLINK_MCP_DEMO`, so it uses Copernicus and Open-Meteo.

Open `http://<ELASTIC_IP>:7860`. That is the URL to submit.

## 6. Check it

```bash
# From your laptop: only 7860 answers.
curl -s -o /dev/null -w "%{http_code}\n" http://<ELASTIC_IP>:7860      # 200
nc -zv -w 3 <ELASTIC_IP> 8000 ; nc -zv -w 3 <ELASTIC_IP> 5432           # both time out

# On the server: Case 4 memory survives a backend restart.
docker compose exec backend python -c "import urllib.request,json;print(urllib.request.urlopen('http://127.0.0.1:8000/memory/farmer-001').read().decode())"
docker compose restart backend
# ask the same again: the facts are still there
```

In Langfuse, filter by **environment = production**: every chat turn from the deployed system is a trace.

## 7. Update to a new version

```bash
cd ~/agrivibes && git pull
docker compose up -d --build
```

Postgres data is in the `pgdata` volume, so it survives rebuilds. **Do not run `docker compose down -v`** unless you want to erase all farmer memory.

## 8. When a service goes down

| Service | What you see | What to do |
|---|---|---|
| backend | The frontend shows an error message | `docker compose logs backend`. `restart: unless-stopped` restarts it. Memory and conversations are in Postgres. |
| FieldSat | The answer says the weather or satellite data is unavailable | `docker compose logs fieldsat`. Check the Copernicus credentials. |
| Postgres | The backend waits (health check) and then refuses to start | `docker compose logs postgres`. Check the disk space and `POSTGRES_PASSWORD`. |

## 9. Cost control and teardown

- OpenAI: a monthly spending limit is set on the key.
- AWS: a budget alert is set, and a t3.medium costs about USD 1/day.
- After the viva:

  ```bash
  docker compose down -v   # stop and erase data
  ```

  Then, in AWS:
  1. Terminate the instance.
  2. Release the Elastic IP (an unattached one is billed).
  3. Delete `agrivibe-sg`.
  4. Revoke the OpenAI, Pinecone, Copernicus and Langfuse keys used on the server.
