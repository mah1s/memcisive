# memcisive container image: runs `memcisive serve` by default, or any memcisive command
# (e.g. `worker`). Settings come from the environment; secrets via *_FILE
# paths (e.g. Docker secrets under /run/secrets/). No .env or keys are copied in.
#
# Two stages: `build` installs memcisive and its dependencies into a virtualenv with
# uv; the runtime image gets only that virtualenv, no uv or build files. Base
# images are pinned by digest, so a rebuild gets the same bits; update the pins
# deliberately (docs/deployment.md: Updating base images).
#
# The runtime needs no writable files (bytecode is compiled at build time): run
# it with a read-only root filesystem, as the compose examples do.

ARG PYTHON_IMAGE=python:3.15-slim@sha256:614f36057c9e5cc2d5e0f537d9e6986170e27bc010d05aefe969ab3e11da9f5f
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.17

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock ./
# The SDK is a workspace member: uv reads its pyproject.toml, but doesn't install it.
COPY sdk/python/pyproject.toml ./sdk/python/
RUN uv sync --locked --no-dev --no-install-project
# Then memcisive itself, as a regular (not editable) package: the runtime needs no src/.
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM ${PYTHON_IMAGE}
LABEL org.opencontainers.image.title="memcisive" \
      org.opencontainers.image.description="Memory for AI agents"
# Fixed ids (10001), so secret files on the host can be owned by exactly this user.
RUN groupadd --system --gid 10001 memcisive \
    && useradd --system --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin memcisive
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
USER 10001
# Health checks are per service in compose: the API server and the worker differ.
ENTRYPOINT ["memcisive"]
CMD ["serve"]
