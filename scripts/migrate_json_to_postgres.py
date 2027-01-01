#!/usr/bin/env python3
"""Copy existing JSON metadata into SQL tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "backend"))

from audiomesh.db import PodcastRecord, VoiceRecord, init_db  # noqa: E402
from audiomesh import db  # noqa: E402


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return data if isinstance(data, dict) else {}


def migrate() -> None:
    init_db()
    voices_doc = _load_json(ROOT / "custom_voices" / "voice_metadata.json")
    voices = voices_doc.get("voices", {})
    profiles = voices_doc.get("profiles", {})
    podcasts_doc = _load_json(ROOT / "podcasts" / "podcast_metadata.json")
    podcasts = podcasts_doc.get("podcasts", podcasts_doc)
    with db.SessionLocal() as session:
        if isinstance(voices, dict):
            for voice_id, payload in voices.items():
                if not isinstance(payload, dict):
                    continue
                merged = dict(payload)
                if isinstance(profiles, dict) and voice_id in profiles:
                    merged["profile"] = profiles[voice_id]
                session.merge(
                    VoiceRecord(
                        id=str(voice_id),
                        name=str(payload.get("name") or voice_id),
                        metadata_json=merged,
                    )
                )
        if isinstance(podcasts, dict):
            iterable = podcasts.items()
        elif isinstance(podcasts, list):
            iterable = [(item.get("id"), item) for item in podcasts if isinstance(item, dict)]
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
