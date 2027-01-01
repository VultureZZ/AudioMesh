# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.11 python3-pip ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1001 audiomesh

WORKDIR /app
COPY services/ml-music/pyproject.toml /app/pyproject.toml
COPY services/ml-music/worker.py /app/worker.py
RUN python3.11 -m pip install --upgrade pip && python3.11 -m pip install .

USER audiomesh
EXPOSE 8102
CMD ["python3.11", "-m", "uvicorn", "worker:app", "--host", "0.0.0.0", "--port", "8102"]
