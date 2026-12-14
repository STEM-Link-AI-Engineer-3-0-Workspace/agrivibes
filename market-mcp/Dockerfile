# syntax=docker/dockerfile:1
# market-mcp: made-up paddy prices over MCP. Build context: this folder.
FROM ghcr.io/astral-sh/uv:0.13.7 AS uv

# ---- stage 1: build the virtual environment ----
FROM python:3.12-slim-bookworm AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Dependencies first: this layer is cached until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
# Then our code (prices.json lives inside the package, so it comes along).
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable

# ---- stage 2: the small runtime image ----
FROM python:3.12-slim-bookworm
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 HOME=/tmp
USER app
EXPOSE 8002
# No /health route on an MCP server, so healthy means "the port accepts connections".
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import socket; socket.create_connection(('127.0.0.1', 8002), 2)"]
CMD ["uvicorn", "market_mcp.asgi:app", "--host", "0.0.0.0", "--port", "8002", "--workers", "1"]