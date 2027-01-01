#!/usr/bin/env python3
"""
Prepare existing custom voices for Qwen3-TTS cloning.

Dry-run by default. Pass --apply to write new sidecar files only.
Never deletes or overwrites combined.wav, original clips, images,
voice sample caches, or voice_metadata.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_PATH = PROJECT_ROOT / "apps" / "backend"
if str(BACKEND_PATH) not in sys.path:
    sys.path.insert(0, str(BACKEND_PATH))

from audiomesh.services.voice_migration import migrate_custom_voices  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migrate custom_voices layout to Qwen3-TTS clone sidecars (dry-run by default)."
    )
    parser.add_argument(
        "--custom-voices-dir",
        default=str(PROJECT_ROOT / "custom_voices"),
        help="Path to the custom_voices directory (default: <repo>/custom_voices)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write missing sidecar files. Without this flag the script only reports.",
    )
    args = parser.parse_args()

    custom_voices_dir = Path(args.custom_voices_dir)
    report = migrate_custom_voices(custom_voices_dir, dry_run=not args.apply)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"Qwen3 custom-voice migration ({mode})")
    print(f"Directory: {report.custom_voices_dir}")
    if report.errors:
        for err in report.errors:
            print(f"ERROR: {err}")
        return 1

    for item in report.items:
        extra = ""
        if item.wrote_files:
            extra = " -> " + ", ".join(item.wrote_files)
        transcript_note = "transcript=yes" if item.has_transcript else "transcript=no (x-vector clone)"
        print(f"[{item.status}] {item.voice_id}: {item.message} ({transcript_note}){extra}")

    errors = [item for item in report.items if item.status == "error"]
    print(
        f"Voices: {len(report.items)}; "
        f"errors: {len(errors)}; "
        f"{'wrote' if args.apply else 'would write'} sidecars for "
        f"{sum(1 for item in report.items if item.status in {'wrote', 'would_write'})} voice(s)."
    )
    if not args.apply:
        print("Re-run with --apply to write new qwen3/ sidecar files.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
