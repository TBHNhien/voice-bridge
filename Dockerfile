FROM python:3.11-slim

ARG ENABLE_CUDA=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WHISPER_MODEL=small \
    WHISPER_DEVICE=cpu \
    WHISPER_COMPUTE_TYPE=int8 \
    WHISPER_CPU_THREADS=2 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$ENABLE_CUDA" = "true" ]; then \
      pip install --no-cache-dir nvidia-cublas-cu12 nvidia-cudnn-cu12 && \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126 && \
      pip install --no-cache-dir "transformers>=5.19" safetensors soundfile soxr && \
      pip install --no-cache-dir --no-deps git+https://github.com/qnguyen3/QUAN-Transcribe; \
    fi

COPY app ./app

EXPOSE 3100

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "3100"]
