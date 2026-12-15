# AgriVibe Deployment Guide

## 1. Server Setup
- Launch an Ubuntu virtual server (e.g., AWS EC2).
- Install Docker and Docker Compose.
- Configure Firewall / Security Group: open ONLY port 7860 (Frontend) publicly and port 22 (SSH) for your IP. Keep backend (8000) and FieldSat (8001) internal.

## 2. Clone & Configure Secrets
- Clone your GitHub repository (main branch).
- Copy .env.example to .env and fill in OPENAI_API_KEY, PINECONE_API_KEY, COPERNICUS_CLIENT_ID, COPERNICUS_CLIENT_SECRET, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY.
- Set LANGFUSE_ENVIRONMENT=production, SPECIALIST_TIMEOUT_S=15, and TOOL_CACHE_TTL_S=300.

## 3. Start Services & Load Knowledge
- Run: docker compose up -d --build
- Upload the 3 sample PDFs in backend/samples/ via POST /documents.
- Ensure any reverse proxy timeout is set to at least 180 seconds.

## 4. Cost Control
- Set a monthly spending limit on OpenAI and a budget alert on your cloud server.
