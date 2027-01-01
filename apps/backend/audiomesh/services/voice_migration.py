"""
Non-destructive Qwen3-TTS sidecar migration for existing custom voices.

Existing installs store clone references as:
  custom_voices/<voice_id>/combined.wav
  custom_voices/<voice_id>/original/
  custom_voices/voice_metadata.json  (names, profiles, transcripts)

Qwen3-TTS clones from a reference clip plus an optional transcript. This module
writes new sidecar files under ``custom_voices/<voice_id>/qwen3/`` and never
deletes or overwrites the original WAV, metadata, or profile.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


SIDECAR_DIRNAME = "qwen3"
SIDECAR_AUDIO_NAME = "ref.wav"
SIDECAR_META_NAME = "ref.json"


@dataclass
class VoiceMigrationItem:
    voice_id: str
    status: str
    message: str
    source_audio: Optional[str] = None
    sidecar_audio: Optional[str] = None
    sidecar_meta: Optional[str] = None
    has_transcript: bool = False
    wrote_files: List[str] = field(default_factory=list)


@dataclass
class MigrationReport:
    dry_run: bool
    custom_voices_dir: str
    items: List[VoiceMigrationItem] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and all(item.status != "error" for item in self.items)


def sidecar_dir(voice_dir: Path) -> Path:
    return voice_dir / SIDECAR_DIRNAME


def sidecar_audio_path(voice_dir: Path) -> Path:
    return sidecar_dir(voice_dir) / SIDECAR_AUDIO_NAME


def sidecar_meta_path(voice_dir: Path) -> Path:
    return sidecar_dir(voice_dir) / SIDECAR_META_NAME


def load_sidecar_reference(voice_dir: Path) -> Optional[Dict[str, Any]]:
    """Return sidecar metadata if both ref.json and the referenced audio exist."""
    meta_path = sidecar_meta_path(voice_dir)
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    audio_name = data.get("ref_audio") or SIDECAR_AUDIO_NAME
    audio_path = Path(audio_name)
    if not audio_path.is_absolute():
        audio_path = sidecar_dir(voice_dir) / audio_path
    if not audio_path.is_file():
        fallback = sidecar_audio_path(voice_dir)
        if fallback.is_file():
            audio_path = fallback
        else:
            return None
    transcript = data.get("ref_text")
    if isinstance(transcript, str):
        transcript = transcript.strip() or None
    else:
        transcript = None
    return {
        "ref_audio_path": audio_path,
        "ref_text": transcript,
        "meta_path": meta_path,
    }


def _load_metadata(metadata_path: Path) -> Dict[str, Any]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Voice metadata not found: {metadata_path}")
    try:
        raw = metadata_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Voice metadata is not valid JSON: {metadata_path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read voice metadata: {metadata_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Voice metadata must be a JSON object: {metadata_path}")
    voices = data.get("voices")
    if voices is None:
        raise ValueError(f"Voice metadata is missing a 'voices' object: {metadata_path}")
    if not isinstance(voices, dict):
        raise ValueError(f"Voice metadata 'voices' must be an object: {metadata_path}")
    return data


def _profile_transcript(voice_data: Dict[str, Any]) -> Optional[str]:
    profile = voice_data.get("profile")
    if not isinstance(profile, dict):
        return None
    transcript = profile.get("transcript")
    if isinstance(transcript, str) and transcript.strip():
        return transcript.strip()
    return None


def _write_new_file(path: Path, writer) -> bool:
    """Write ``path`` only if it does not already exist. Returns True if written."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    writer(path)
    return True


def migrate_custom_voices(
    custom_voices_dir: Path,
    *,
    dry_run: bool = True,
    metadata_path: Optional[Path] = None,
) -> MigrationReport:
    """
    Prepare Qwen3-TTS clone sidecars for every custom voice in metadata.

    Dry-run is the default. Apply mode writes only missing sidecar files and
    never deletes or overwrites combined.wav, original clips, images, sample
    caches, or voice_metadata.json.
    """
    custom_voices_dir = Path(custom_voices_dir)
    metadata_path = Path(metadata_path) if metadata_path else custom_voices_dir / "voice_metadata.json"
    report = MigrationReport(dry_run=dry_run, custom_voices_dir=str(custom_voices_dir))

    try:
        data = _load_metadata(metadata_path)
    except (FileNotFoundError, ValueError) as exc:
        report.errors.append(str(exc))
        return report

    voices: Dict[str, Any] = data["voices"]
    for voice_id, voice_data in voices.items():
        if not isinstance(voice_data, dict):
            report.items.append(
                VoiceMigrationItem(
                    voice_id=str(voice_id),
                    status="error",
                    message="Voice metadata entry is not an object",
                )
            )
            continue

        voice_type = voice_data.get("type", "custom")
        if voice_type == "voice_design":
            report.items.append(
                VoiceMigrationItem(
                    voice_id=str(voice_id),
                    status="skipped",
                    message="VoiceDesign voices have no clone reference audio",
                )
            )
            continue

        voice_dir = custom_voices_dir / str(voice_id)
        combined = voice_dir / "combined.wav"
        if not combined.is_file():
            report.items.append(
                VoiceMigrationItem(
                    voice_id=str(voice_id),
                    status="error",
                    message=f"Missing reference audio: {combined}",
                    source_audio=str(combined),
                )
            )
            continue

        transcript = _profile_transcript(voice_data)
        dest_audio = sidecar_audio_path(voice_dir)
        dest_meta = sidecar_meta_path(voice_dir)
        planned: List[str] = []
        if not dest_audio.exists():
            planned.append(str(dest_audio))
        if not dest_meta.exists():
            planned.append(str(dest_meta))

        if dry_run:
            if planned:
                status = "would_write"
                message = "Would write Qwen3 sidecar files; originals stay in place"
            else:
                status = "already_migrated"
                message = "Sidecar files already exist; nothing to write"
            report.items.append(
                VoiceMigrationItem(
                    voice_id=str(voice_id),
                    status=status,
                    message=message,
                    source_audio=str(combined),
                    sidecar_audio=str(dest_audio),
                    sidecar_meta=str(dest_meta),
                    has_transcript=bool(transcript),
                    wrote_files=planned,
                )
            )
            continue

        wrote: List[str] = []
        try:
            if _write_new_file(dest_audio, lambda p, src=combined: shutil.copy2(src, p)):
                wrote.append(str(dest_audio))
            payload = {
                "voice_id": str(voice_id),
                "ref_audio": SIDECAR_AUDIO_NAME,
                "ref_text": transcript,
                "source_audio": "combined.wav",
                "engine": "qwen3",
            }

            def _write_meta(path: Path, body=payload) -> None:
                path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")

            if _write_new_file(dest_meta, _write_meta):
                wrote.append(str(dest_meta))
        except OSError as exc:
            report.items.append(
                VoiceMigrationItem(
                    voice_id=str(voice_id),
                    status="error",
                    message=f"Failed to write sidecar files: {exc}",
                    source_audio=str(combined),
                    sidecar_audio=str(dest_audio),
                    sidecar_meta=str(dest_meta),
                    has_transcript=bool(transcript),
                )
            )
            continue

        if wrote:
            status = "wrote"
            message = "Wrote Qwen3 sidecar files; originals unchanged"
        else:
            status = "already_migrated"
            message = "Sidecar files already exist; nothing to write"
        report.items.append(
            VoiceMigrationItem(
                voice_id=str(voice_id),
                status=status,
                message=message,
                source_audio=str(combined),
                sidecar_audio=str(dest_audio),
                sidecar_meta=str(dest_meta),
                has_transcript=bool(transcript),
                wrote_files=wrote,
            )
        )

    return report
