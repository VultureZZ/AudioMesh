"""Qwen3 custom-voice migration tests with isolated temp fixtures."""
from __future__ import annotations

import json
import wave
from pathlib import Path

from vibevoice.services.voice_migration import migrate_custom_voices


def _write_silent_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(b"\x00\x00" * 2400)


def _fixture_voices(root: Path) -> Path:
    voice_dir = root / "jad_abumrad"
    (voice_dir / "original").mkdir(parents=True)
    _write_silent_wav(voice_dir / "combined.wav")
    _write_silent_wav(voice_dir / "original" / "file_1.wav")
    metadata = {
        "voices": {
            "jad_abumrad": {
                "name": "Jad Abumrad",
                "description": "Radiolab - NPR Host",
                "type": "custom",
                "audio_files": ["file_1.wav"],
                "gender": "male",
                "profile": {
                    "cadence": "Stop-start delivery.",
                    "tone": "Inquisitive.",
                    "profile_text": "Jad Abumrad profile.",
                    "transcript": "and they chewed it down because they did not want some big government",
                },
            }
        },
        "profiles": {},
    }
    (root / "voice_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return root


def test_migration_dry_run_writes_nothing(tmp_path: Path):
    root = _fixture_voices(tmp_path / "custom_voices")
    original_meta = (root / "voice_metadata.json").read_text(encoding="utf-8")
    original_wav = (root / "jad_abumrad" / "combined.wav").read_bytes()

    report = migrate_custom_voices(root, dry_run=True)
    assert report.ok
    assert report.items[0].status == "would_write"
    assert not (root / "jad_abumrad" / "qwen3").exists()
    assert (root / "voice_metadata.json").read_text(encoding="utf-8") == original_meta
    assert (root / "jad_abumrad" / "combined.wav").read_bytes() == original_wav


def test_migration_apply_is_idempotent_and_non_destructive(tmp_path: Path):
    root = _fixture_voices(tmp_path / "custom_voices")
    original_meta = (root / "voice_metadata.json").read_text(encoding="utf-8")
    original_wav = (root / "jad_abumrad" / "combined.wav").read_bytes()
    original_clip = (root / "jad_abumrad" / "original" / "file_1.wav").read_bytes()

    first = migrate_custom_voices(root, dry_run=False)
    assert first.ok
    assert first.items[0].status == "wrote"
    sidecar_wav = root / "jad_abumrad" / "qwen3" / "ref.wav"
    sidecar_json = root / "jad_abumrad" / "qwen3" / "ref.json"
    assert sidecar_wav.is_file()
    payload = json.loads(sidecar_json.read_text(encoding="utf-8"))
    assert payload["ref_text"].startswith("and they chewed it down")
    assert payload["source_audio"] == "combined.wav"

    second = migrate_custom_voices(root, dry_run=False)
    assert second.ok
    assert second.items[0].status == "already_migrated"
    assert (root / "voice_metadata.json").read_text(encoding="utf-8") == original_meta
    assert (root / "jad_abumrad" / "combined.wav").read_bytes() == original_wav
    assert (root / "jad_abumrad" / "original" / "file_1.wav").read_bytes() == original_clip
    profile = json.loads((root / "voice_metadata.json").read_text(encoding="utf-8"))
    assert profile["voices"]["jad_abumrad"]["profile"]["profile_text"] == "Jad Abumrad profile."


def test_migration_missing_audio_is_error(tmp_path: Path):
    root = _fixture_voices(tmp_path / "custom_voices")
    (root / "jad_abumrad" / "combined.wav").unlink()
    report = migrate_custom_voices(root, dry_run=False)
    assert not report.ok
    assert report.items[0].status == "error"
    assert "Missing reference audio" in report.items[0].message
    assert not (root / "jad_abumrad" / "qwen3" / "ref.wav").exists()


def test_migration_bad_metadata_is_error(tmp_path: Path):
    root = tmp_path / "custom_voices"
    root.mkdir()
    (root / "voice_metadata.json").write_text("{bad", encoding="utf-8")
    report = migrate_custom_voices(root, dry_run=True)
    assert not report.ok
    assert report.errors
    assert "not valid JSON" in report.errors[0]


def test_migration_missing_metadata_file_is_error(tmp_path: Path):
    root = tmp_path / "custom_voices"
    root.mkdir()
    report = migrate_custom_voices(root, dry_run=True)
    assert not report.ok
    assert "not found" in report.errors[0]
