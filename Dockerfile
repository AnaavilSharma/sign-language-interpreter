# Sign Language Interpreter server + web app, CPU only. Models are mounted from ./artifacts, not baked in.
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# Exact versions from uv.lock. The server never imports torch (training only), so torch and its
# CUDA wheels (several GB on Linux) are left out of the image.
RUN uv export --frozen --no-dev --no-emit-project --no-hashes -o /tmp/req.txt \
    && grep -v -E '^(torch|triton|nvidia-)' /tmp/req.txt > /tmp/req-server.txt \
    && uv pip install --system --no-cache -r /tmp/req-server.txt
RUN mkdir -p assets/mediapipe && curl -sSfL -o assets/mediapipe/holistic_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task
COPY data/ data/
COPY inference/ inference/
COPY server/ server/
COPY configs/ configs/
COPY --from=web /web/dist web/dist
RUN useradd -m signbridge && mkdir -p cache && chown signbridge cache
USER signbridge
ENV SIGNBRIDGE_DB=/app/cache/signbridge.db PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK CMD curl -sf http://localhost:8000/api/languages || exit 1
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
