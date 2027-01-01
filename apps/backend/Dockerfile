# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/apps/backend \
    CUSTOM_VOICES_DIR=/data/custom_voices \
    OUTPUT_DIR=/data/outputs \
    PODCASTS_DIR=/data/podcasts \
    TRANSCRIPTS_DIR=/data/transcripts \
    MUSIC_OUTPUT_DIR=/data/outputs/music \
    MUSIC_REFERENCE_DIR=/data/outputs/music/reference \
    AUDIO_TOOLS_DIR=/data/outputs/audio_tools

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1001 audiomesh \
    && mkdir -p /data/custom_voices /data/outputs /data/podcasts /data/transcripts \
    && chown -R audiomesh:audiomesh /data

WORKDIR /app
COPY apps/backend/pyproject.toml /app/apps/backend/pyproject.toml
COPY apps/backend/audiomesh /app/apps/backend/audiomesh
COPY apps/backend/app /app/apps/backend/app
COPY assets /app/assets
RUN pip install --upgrade pip && pip install /app/apps/backend \
    && chown -R audiomesh:audiomesh /app /data

USER audiomesh
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "audiomesh.main:app", "--host", "0.0.0.0", "--port", "8000"]
