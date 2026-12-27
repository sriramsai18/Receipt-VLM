# syntax=docker/dockerfile:1
# Two images from one file:
#   docker build --target mock -t invoice-extractor:mock .   # CPU, fixed answer (CI, API contract)
#   docker build --target gpu  -t invoice-extractor:gpu  .   # real model, NVIDIA GPU (T4 or better)
#   docker run --gpus all -p 8000:8000 -e EXTRACTOR_ADAPTER=<hf-user>/<adapter> \
#       -e HF_TOKEN=... -v hf-cache:/models invoice-extractor:gpu

FROM python:3.11-slim AS mock
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements/core.txt requirements/serve.txt requirements/
RUN pip install --no-cache-dir -r requirements/serve.txt
COPY extractor extractor
COPY api api
ENV EXTRACTOR_BACKEND=mock
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime AS gpu
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/models
COPY requirements/ requirements/
RUN pip install --no-cache-dir -r requirements/serve-gpu.txt
COPY extractor extractor
COPY api api
# t4-4bit fits a 16 GB card; use EXTRACTOR_LOAD_MODE=bf16 on L4 / A10G / A100
ENV EXTRACTOR_BACKEND=qwen EXTRACTOR_LOAD_MODE=t4-4bit EXTRACTOR_DEVICE=cuda:0
EXPOSE 8000
# first start downloads ~16 GB of weights into /models
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
