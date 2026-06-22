FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy

# Install uv (fast Python package manager)
RUN pip install --no-cache-dir uv

# Install system libs.
# - `libsndfile1` is the runtime dep for `soundfile` (used by pyannote.audio).
# - `build-essential` provides `gcc`/`g++` so C-extension deps (webrtcvad,
#   and pyannote.audio / torch under the `[diarization]` extra) can compile.
# `--no-install-recommends` keeps the image lean; `rm -rf` keeps the layer small.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency manifests first for layer caching
COPY pyproject.toml uv.lock* ./

# Install dependencies only — skip building the project itself to avoid
# uv_build needing src/ present at install time.
#
# `UV_EXTRAS` is a build-arg so the heavy `[diarization]` extra
# (`pyannote.audio` + `torch` ≈ 3 GB) is opt-in. The default image is
# lean and only includes the `[redis]` extra. To opt into diarization:
#   docker build --build-arg UV_EXTRAS="redis diarization" \
#     -t clinical-scribe:diarization .
ARG UV_EXTRAS=redis
RUN uv sync --frozen --no-install-project --extra ${UV_EXTRAS}

# Copy the source
COPY src ./src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app"

EXPOSE 8000

# Default command runs the API. Override with the worker script in
# production to scale out the workers independently.
CMD ["uv", "run", "clinical-scribe"]
