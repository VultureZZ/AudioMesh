"""Kokoro-82M preset-voice tier with a deterministic CPU fallback for tests."""

from __future__ import annotations

import math
import os
import struct
import wave
from pathlib import Path


KOKORO_PRESET_VOICES = ("af_heart", "af_bella", "am_adam", "am_michael")


def kokoro_available() -> bool:
    if os.getenv("AUDIOMESH_MOCK_INFERENCE", "1") != "0":
        return True
    try:
        import kokoro  # noqa: F401

        return True
    except Exception:
        return False


def synthesize_kokoro_preview(text: str, voice: str, output_path: Path) -> Path:
    """Generate a short preset-voice clip.

    When Kokoro is not installed, write a quiet tone so API and CI paths stay testable.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if os.getenv("AUDIOMESH_MOCK_INFERENCE", "1") == "0":
        try:
            from kokoro import KPipeline

            pipeline = KPipeline(lang_code="a")
            samples = []
            for _, _, audio in pipeline(text, voice=voice):
                samples.extend(audio.tolist() if hasattr(audio, "tolist") else list(audio))
            _write_wav(output_path, samples, 24000)
            return output_path
        except Exception:
            pass
    duration = max(0.3, min(2.0, len(text) / 40.0))
    rate = 24000
    frames = int(duration * rate)
    samples = [0.1 * math.sin(2 * math.pi * 220 * i / rate) for i in range(frames)]
    _write_wav(output_path, samples, rate)
    return output_path


def _write_wav(path: Path, samples: list[float], sample_rate: int) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        packed = b"".join(struct.pack("<h", max(-32767, min(32767, int(sample * 32767)))) for sample in samples)
        handle.writeframes(packed)
