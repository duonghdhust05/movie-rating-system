FROM python:3.12-slim

WORKDIR /app

# Cai dat uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY ui ./ui

RUN uv sync --no-dev

EXPOSE 8000 8501

# Mac dinh khoi chay FastAPI; docker-compose se override command cho tung service
CMD ["uv", "run", "uvicorn", "movierating.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
