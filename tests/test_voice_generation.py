"""Optional GPU voice-generation smoke test."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("AUDIOMESH_RUN_GPU_TESTS") != "1",
    reason="GPU voice generation is skipped in CPU CI; set AUDIOMESH_RUN_GPU_TESTS=1 to run",
)


def test_voice_generation_smoke() -> None:
    from audiomesh.services.voice_generator import voice_generator

    output_path = voice_generator.generate_speech(
        transcript="Speaker 1: Hello from the GPU smoke test.",
        speakers=["Alice"],
        language="en",
    )
    assert output_path.exists()
    assert output_path.stat().st_size > 0
