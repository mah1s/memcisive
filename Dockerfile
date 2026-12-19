# memai container image: runs `memai serve` by default, or any memai command
# (e.g. `worker`). Settings come from the environment; secrets via *_FILE
# paths (e.g. Docker secrets under /run/secrets/). No .env or keys are copied in.
FROM python:3.15-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

RUN useradd --system --no-create-home memai
USER memai

ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT ["memai"]
CMD ["serve"]
