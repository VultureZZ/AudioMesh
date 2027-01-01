"""
TTS backend abstraction and implementations.

Provides a unified interface for Qwen3-TTS generation.
"""
from .base import SpeakerRef, TTSBackend
from .qwen3_backend import Qwen3Backend
from .segments import TranscriptSegment, parse_transcript_into_segments, strip_inline_pause_markers

__all__ = [
    "SpeakerRef",
    "TranscriptSegment",
    "TTSBackend",
    "Qwen3Backend",
    "parse_transcript_into_segments",
    "strip_inline_pause_markers",
]
