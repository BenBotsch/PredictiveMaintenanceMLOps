# Serving image: the API with one exported bundle, without MLflow or the training data.
# Build after `pmm fetch` or `pmm export`, so that bundle/ exists.
# A stage of its own, so that Dependabot sees new uv versions.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

# Patch version and digest: a new patch release reaches Dependabot as a version update.
FROM python:3.12.16-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS base
WORKDIR /app

# uv, its cache and the sources stay in this stage; the image gets only the environment.
FROM base AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups --no-editable

FROM base
RUN useradd --system --uid 10001 app
COPY --from=build /app/.venv ./.venv
COPY bundle ./bundle
USER app
EXPOSE 8000
HEALTHCHECK CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["/app/.venv/bin/pmm", "serve", "--host", "0.0.0.0", "--port", "8000"]
