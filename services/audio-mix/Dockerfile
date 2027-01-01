# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1001 audiomesh

WORKDIR /app
COPY services/audio-mix/pyproject.toml /app/pyproject.toml
COPY services/audio-mix/worker.py /app/worker.py
RUN pip install --upgrade pip && pip install .

USER audiomesh
EXPOSE 8104
CMD ["uvicorn", "worker:app", "--host", "0.0.0.0", "--port", "8104"]
