# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.11 python3.11-venv python3-pip ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1001 audiomesh

WORKDIR /app
COPY services/ml-tts/pyproject.toml /app/pyproject.toml
COPY services/ml-tts/worker.py /app/worker.py
RUN python3.11 -m pip install --upgrade pip \
    && python3.11 -m pip install .

USER audiomesh
EXPOSE 8101
CMD ["python3.11", "-m", "uvicorn", "worker:app", "--host", "0.0.0.0", "--port", "8101"]
