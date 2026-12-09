FROM python:3.12-slim

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

COPY app.py ./
COPY movie_assistant/ movie_assistant/
COPY examples/ examples/

USER nobody
ENTRYPOINT ["/app/.venv/bin/python", "app.py"]
