#!/usr/bin/env python3
"""Copy existing JSON metadata into Postgres/SQLite tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "backend"))

from audiomesh.db import PodcastRecord, SessionLocal, VoiceRecord, init_db  # noqa: E402


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def migrate() -> None:
    init_db()
    voices = _load_json(ROOT / "custom_voices" / "voices_metadata.json")
    podcasts = _load_json(ROOT / "podcasts" / "podcast_metadata.json")
    with SessionLocal() as session:
        for voice_id, payload in (voices.items() if isinstance(voices, dict) else []):
            if not isinstance(payload, dict):
                continue
            session.merge(
                VoiceRecord(
                    id=str(voice_id),
                    name=str(payload.get("name") or voice_id),
                    metadata_json=payload,
                )
            )
        items = podcasts.get("podcasts", podcasts) if isinstance(podcasts, dict) else podcasts
        if isinstance(items, dict):
            iterable = items.items()
        elif isinstance(items, list):
            iterable = [(item.get("id"), item) for item in items if isinstance(item, dict)]
        else:
            iterable = []
        for podcast_id, payload in iterable:
            if not podcast_id or not isinstance(payload, dict):
                continue
            session.merge(
                PodcastRecord(
                    id=str(podcast_id),
                    title=payload.get("title"),
                    metadata_json=payload,
                )
            )
        session.commit()
    print("JSON metadata migration complete")


if __name__ == "__main__":
    migrate()
