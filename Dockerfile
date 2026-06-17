FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy

# Install uv (fast Python package manager)
RUN pip install --no-cache-dir uv

WORKDIR /app

# Copy dependency manifests first for layer caching
COPY pyproject.toml uv.lock* ./

# Install dependencies only — skip building the project itself to avoid
# uv_build needing src/ present at install time.
RUN uv sync --frozen --no-install-project --extra redis

# Copy the source
COPY src ./src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app"

EXPOSE 8000

# Default command runs the API. Override with the worker script in
# production to scale out the workers independently.
CMD ["uv", "run", "clinical-scribe"]
