# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.14 AS uv
FROM python:3.12-slim-bookworm

COPY --from=uv /uv /usr/local/bin/uv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home slcm \
    && install -d -o slcm -g slcm /app/.cache/fastembed

WORKDIR /app
COPY .python-version pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --extra web --extra local

COPY src ./src
COPY backend ./backend
COPY contracts/examples/scholarship-bundle.json ./contracts/examples/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --extra web --extra local

USER slcm
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
