FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AEGISX_HOST=0.0.0.0 \
    AEGISX_PORT=8000 \
    AEGISX_RELOAD=false \
    AEGISX_INCLUDE_LLM=false

# System dependencies for OpenCV, MediaPipe, and video decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Main environment (FastAPI + MediaPipe + CPU forensic tools)
# GPU environment (PyTorch CPU wheels + timm + CLIP/UnivFD + SBI + Xception + FreqNet)
COPY requirements-main.txt requirements-render-gpu.txt ./

RUN python -m venv .venv_main \
    && .venv_main/bin/pip install --upgrade pip \
    && .venv_main/bin/pip install -r requirements-main.txt

RUN python -m venv .venv_gpu \
    && .venv_gpu/bin/pip install --upgrade pip \
    && .venv_gpu/bin/pip install -r requirements-render-gpu.txt

COPY core/ ./core/
COPY utils/ ./utils/
COPY web/ ./web/
COPY scripts/ ./scripts/
COPY run_web.py verify_tools.py pyproject.toml .env.example ./

RUN mkdir -p models logs downloads/web_uploads

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:${PORT:-8000}/health || exit 1

# Download missing weights at container boot (no-op if mounted/cached), then start server
CMD ["/bin/sh", "-c", ".venv_main/bin/python scripts/download_models.py && exec .venv_main/bin/python run_web.py"]
