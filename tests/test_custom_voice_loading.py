"""Voice loading and Qwen3 clone-reference tests using isolated temp fixtures."""
from __future__ import annotations

import json
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from audiomesh.models.voice_storage import VoiceStorage
from audiomesh.services.tts.qwen3_backend import resolve_speaker_to_qwen3_ref
from audiomesh.services.voice_manager import VoiceManager


def _write_silent_wav(path: Path, duration_ms: int = 200) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 24000
    n_frames = int(sample_rate * duration_ms / 1000)
    with wave.open(str(path), "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * n_frames)


def _write_layout(root: Path, *, include_transcript: bool = True) -> Path:
    voice_id = "marcus_parks"
    voice_dir = root / voice_id
    (voice_dir / "original").mkdir(parents=True)
    _write_silent_wav(voice_dir / "combined.wav")
    _write_silent_wav(voice_dir / "original" / "file_1.wav")
    samples = root / "voice_samples"
    samples.mkdir()
    _write_silent_wav(samples / f"{voice_id}.wav")
    (samples / f"{voice_id}.json").write_text(
        json.dumps(
            {
                "content_hash": "abc",
                "language": "en",
                "voice_id": voice_id,
                "sample_version": "1",
            }
        ),
        encoding="utf-8",
    )
    profile = {
        "cadence": "Measured pace.",
        "tone": "Conversational.",
        "profile_text": "Marcus Parks profile.",
    }
    if include_transcript:
        profile["transcript"] = "Of course, and I'm sure that those have been sold."
    metadata = {
        "voices": {
            voice_id: {
                "name": "Marcus Parks",
                "description": "Last podcast on the left's Marcus Park.",
                "type": "custom",
                "created_at": "2026-04-08T03:08:23.000307Z",
                "audio_files": ["file_1.wav"],
                "language_code": "en",
                "gender": "male",
                "profile": profile,
            },
            "bill_clinton": {
                "name": "Bill Clinton",
                "description": "",
                "type": "custom",
                "created_at": "2026-02-05T16:38:09.587624Z",
                "audio_files": ["file_1.wav", "file_2.wav"],
                "language_code": "en",
                "gender": "male",
                "profile": {
                    "cadence": "Deliberate.",
                    "tone": "Warm.",
                    "profile_text": "Bill Clinton profile.",
                },
            },
        },
        "profiles": {},
    }
    clinton_dir = root / "bill_clinton"
    (clinton_dir / "original").mkdir(parents=True)
    _write_silent_wav(clinton_dir / "combined.wav")
    (root / "voice_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return root


def _isolated_manager(root: Path) -> tuple[VoiceStorage, VoiceManager]:
    storage = VoiceStorage(root / "voice_metadata.json")
    manager = VoiceManager(custom_voices_dir=root, storage=storage)
    return storage, manager


def _write_decoy_repo_voices(root: Path) -> Path:
    """Populate a checkout-like custom_voices folder that tests must ignore."""
    root.mkdir(parents=True, exist_ok=True)
    voice_dir = root / "marcus_parks"
    voice_dir.mkdir()
    _write_silent_wav(voice_dir / "combined.wav")
    (root / "voice_metadata.json").write_text(
        json.dumps(
            {
                "voices": {
                    "marcus_parks": {
                        "name": "Marcus Parks",
                        "type": "custom",
                        "audio_files": ["file_1.wav"],
                    },
                    "decoy_only_voice": {
                        "name": "Decoy Only",
                        "type": "custom",
                        "audio_files": ["file_1.wav"],
                    },
                },
                "profiles": {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    decoy_only = root / "decoy_only_voice"
    decoy_only.mkdir()
    _write_silent_wav(decoy_only / "combined.wav")
    return root


@pytest.fixture
def voices_env(tmp_path: Path):
    root = _write_layout(tmp_path / "custom_voices")
    storage, manager = _isolated_manager(root)
    yield root, storage, manager


def test_loads_existing_custom_voice_layout(voices_env):
    root, _storage, manager = voices_env
    listed = {voice["id"]: voice for voice in manager.list_all_voices()}
    assert "marcus_parks" in listed
    assert listed["marcus_parks"]["name"] == "Marcus Parks"
    assert listed["marcus_parks"]["profile"]["cadence"] == "Measured pace."
    assert listed["Alice"]["type"] == "default"

    by_id = manager.get_voice("marcus_parks")
    by_name = manager.get_voice_by_name("Marcus Parks")
    assert by_id is not None and by_name is not None
    assert by_id["id"] == by_name["id"] == "marcus_parks"

    path = manager.get_voice_path("marcus_parks")
    assert path == root / "marcus_parks" / "combined.wav"
    assert path.exists()


def test_generation_resolves_voice_id_and_name(voices_env):
    _root, _storage, manager = voices_env
    ref_by_id = resolve_speaker_to_qwen3_ref("marcus_parks", manager)
    ref_by_name = resolve_speaker_to_qwen3_ref("Marcus Parks", manager)
    assert ref_by_id.ref_audio_path == ref_by_name.ref_audio_path
    assert ref_by_id.ref_text == "Of course, and I'm sure that those have been sold."
    assert ref_by_id.use_custom_voice is False


def test_clone_without_transcript_uses_combined_wav(voices_env):
    root, _storage, manager = voices_env
    clone_ref = manager.get_clone_reference("bill_clinton")
    assert clone_ref is not None
    assert clone_ref["ref_audio_path"] == root / "bill_clinton" / "combined.wav"
    assert clone_ref["ref_text"] is None
    speaker = resolve_speaker_to_qwen3_ref("bill_clinton", manager)
    assert speaker.ref_audio_path == clone_ref["ref_audio_path"]
    assert speaker.ref_text is None


def test_missing_combined_wav_fails(voices_env):
    root, _storage, manager = voices_env
    (root / "marcus_parks" / "combined.wav").unlink()
    assert manager.get_voice_path("marcus_parks") is None
    with pytest.raises(ValueError, match="Voice file not found"):
        resolve_speaker_to_qwen3_ref("marcus_parks", manager)


def test_bad_metadata_does_not_crash_listing(tmp_path: Path):
    root = tmp_path / "custom_voices"
    root.mkdir()
    (root / "voice_metadata.json").write_text("{not-json", encoding="utf-8")
    _storage, manager = _isolated_manager(root)
    voices = manager.list_all_voices()
    names = {voice["name"] for voice in voices}
    assert "Alice" in names
    assert manager.get_voice("marcus_parks") is None


def test_unknown_voice_id_fails(voices_env):
    _root, _storage, manager = voices_env
    with pytest.raises(ValueError, match="Voice not found"):
        resolve_speaker_to_qwen3_ref("does_not_exist", manager)


def test_isolated_manager_ignores_populated_decoy_folder(tmp_path: Path, monkeypatch):
    decoy = _write_decoy_repo_voices(tmp_path / "repo_custom_voices")
    isolated = tmp_path / "isolated_custom_voices"
    isolated.mkdir()
    (isolated / "voice_metadata.json").write_text("{not-json", encoding="utf-8")

    from audiomesh.config import config
    from audiomesh.models import voice_storage as voice_storage_module

    monkeypatch.setattr(config, "CUSTOM_VOICES_DIR", decoy)
    decoy_storage = VoiceStorage(decoy / "voice_metadata.json")
    monkeypatch.setattr(voice_storage_module, "voice_storage", decoy_storage)

    _storage, manager = _isolated_manager(isolated)
    listed_ids = {voice["id"] for voice in manager.list_all_voices()}
    assert "Alice" in listed_ids
    assert "marcus_parks" not in listed_ids
    assert "decoy_only_voice" not in listed_ids
    assert manager.get_voice("marcus_parks") is None
    assert manager.get_voice("decoy_only_voice") is None

    # The decoy folder itself still has the voices; isolation is on the manager.
    decoy_manager = VoiceManager(custom_voices_dir=decoy, storage=decoy_storage)
    assert decoy_manager.get_voice("marcus_parks") is not None


def test_legacy_backend_name_falls_back_to_qwen3():
    from audiomesh.services import voice_generator as vg

    with patch.object(vg.config, "TTS_BACKEND", "vibevoice"):
        assert vg._resolved_tts_backend_name() == "qwen3"
