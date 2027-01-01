"""
Routes generation requests to ACE-Step or skip.

Stable Audio Open was an unimplemented stub and has been removed. SFX categories
use ACE-Step when fallback is enabled.
"""

from __future__ import annotations

import logging
from typing import Literal

logger = logging.getLogger(__name__)

BackendName = Literal["acestep", "skip"]

_MUSIC_CATEGORIES = frozenset(
    {
        "music_bed",
        "music_transition",
        "music_intro",
        "music_outro",
    }
)
_SFX_CATEGORIES = frozenset(
    {
        "sfx_impact",
        "sfx_riser",
        "sfx_whoosh",
        "sfx_ambience",
        "sfx_laugh",
        "sfx_reveal",
    }
)


class PromptRouter:
    """Decides which generator handles a library ``category`` string."""

    def __init__(self) -> None:
        self._sfx_fallback_to_acestep = True
        try:
            from audiomesh.config import config  # type: ignore

            self._sfx_fallback_to_acestep = bool(getattr(config, "SFX_FALLBACK_TO_ACESTEP", True))
        except Exception:
            pass

    def route(self, category: str) -> BackendName:
        c = (category or "").strip()
        if c in _MUSIC_CATEGORIES:
            return "acestep"
        if c in _SFX_CATEGORIES or c == "foley":
            if self._sfx_fallback_to_acestep:
                return "acestep"
            logger.warning("SFX fallback disabled; skipping category=%s", c)
            return "skip"
        logger.warning("Unknown category for PromptRouter: %s", c)
        return "skip"

    def apply_genre_prompt_modifiers(
        self,
        prompt: str,
        category: str,
        genre_template: object | None = None,
    ) -> str:
        """Wrap prompts sent to ACE-Step with genre template modifiers."""
        from app.services.genre_templates import apply_generation_prompt_modifiers

        return apply_generation_prompt_modifiers(prompt, category, genre_template)
