# NexusStitch 360: one image with the API, the built dashboard and pipeline artifacts.
# CI (.github/workflows/ci.yml) builds it and smoke-tests it together with Neo4j.
#   docker build -t nexusstitch .                       # small dataset baked in
#   docker build --build-arg SCALE=full -t nexusstitch .
#   docker run -p 8000:8000 nexusstitch                 # API + dashboard on http://localhost:8000
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# linux/amd64: PyFlink 1.20 publishes no Linux arm64 wheel (Apple Silicon runs this image under emulation).
# bookworm: Debian 13 (trixie) no longer ships OpenJDK 17.
FROM --platform=linux/amd64 python:3.11-slim-bookworm
# libgomp1: the OpenMP runtime LightGBM links against (not in the slim image)
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps apache-flink==1.20.6 apache-flink-libraries==1.20.6
COPY backend/ backend/
COPY --from=web /web/dist frontend/dist
ARG SCALE=small
RUN python -m backend.pipeline --scale ${SCALE} --skip-neo4j
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
