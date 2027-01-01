"""Resolve cached Qwen3-TTS Hub ids to local snapshots without network access."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from audiomesh.services.tts.qwen3_backend import resolve_qwen_pretrained_path


def test_existing_local_model_dir_is_returned(tmp_path: Path):
    model_dir = tmp_path / "local-qwen"
    model_dir.mkdir()
    assert resolve_qwen_pretrained_path(str(model_dir)) == str(model_dir.resolve())


def test_cached_hub_id_resolves_to_snapshot(tmp_path: Path):
    snapshot = tmp_path / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)

    with patch(
        "audiomesh.services.tts.qwen3_backend._local_snapshot_for_repo",
        return_value=str(snapshot),
    ) as mocked:
        resolved = resolve_qwen_pretrained_path("Qwen/Qwen3-TTS-12Hz-1.7B-Base")

    mocked.assert_called_once_with("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    assert resolved == str(snapshot)


def test_missing_cache_keeps_hub_id():
    with patch(
        "audiomesh.services.tts.qwen3_backend._local_snapshot_for_repo",
        return_value=None,
    ):
        resolved = resolve_qwen_pretrained_path("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    assert resolved == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
