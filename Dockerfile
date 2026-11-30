# AeroClassify — production image (CPU inference).
#
#   docker build -t aeroclassify .
#   docker run -p 5000:5000 -v "$(pwd)/checkpoints:/app/checkpoints:ro" aeroclassify
#
# Checkpoints are NOT baked into the image (~430 MB); mount them at runtime.
# Loading all three models needs roughly 1.5–2 GB of RAM.

# ── 1. Build the React frontend ───────────────────────────────────────
FROM node:22-alpine AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ── 2. Python runtime ─────────────────────────────────────────────────
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AEROCLASSIFY_HOST=0.0.0.0 \
    AEROCLASSIFY_PORT=5000
WORKDIR /app

# CPU-only PyTorch keeps the image far smaller than the CUDA build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY utils.py ./
COPY backend/ backend/
COPY results/ results/
COPY --from=frontend /build/dist frontend/dist

RUN useradd --create-home appuser && mkdir -p checkpoints && chown -R appuser /app
USER appuser

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/api/health').status == 200 else 1)"
CMD ["python", "-m", "backend.serve"]
