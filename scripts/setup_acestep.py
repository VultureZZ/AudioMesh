#!/usr/bin/env python3
"""
Setup script for ACE-Step music generation dependencies.

Clones ACE-Step-1.5 and runs `uv sync` in that checkout.
Qwen3-TTS speech models download on first use and do not need this script.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

ACESTEP_REPO_URL = "https://github.com/ace-step/ACE-Step-1.5.git"
ACESTEP_REPO_DIR = Path(__file__).parent.parent / "ACE-Step-1.5"


def run_command(cmd, cwd=None, check=True):
    """Run a shell command and return the result."""
    print(f"Running: {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    result = subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr and result.returncode != 0:
        print(f"Error: {result.stderr}", file=sys.stderr)
    return result


def clone_ace_step_repo():
    """Clone ACE-Step repository used by AudioMesh music generation."""
    if ACESTEP_REPO_DIR.exists():
        print(f"ACE-Step repository already exists at {ACESTEP_REPO_DIR}")
        print("Skipping clone. To re-clone, delete the directory first.")
        return True

    print(f"Cloning ACE-Step repository to {ACESTEP_REPO_DIR}...")
    try:
        run_command(
            ["git", "clone", "--depth", "1", ACESTEP_REPO_URL, str(ACESTEP_REPO_DIR)]
        )
        print("ACE-Step repository cloned successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Failed to clone ACE-Step repository: {e}", file=sys.stderr)
        return False


def install_ace_step_dependencies():
    """Install ACE-Step dependencies with uv sync."""
    if not ACESTEP_REPO_DIR.exists():
        print("ACE-Step repository not found. Run clone first.", file=sys.stderr)
        return False

    uv_binary = shutil.which("uv")
    if not uv_binary:
        print(
            "`uv` was not found in PATH. Install it first: https://astral.sh/uv/install.sh",
            file=sys.stderr,
        )
        return False

    print("Installing ACE-Step dependencies with uv sync...")
    try:
        run_command([uv_binary, "sync"], cwd=str(ACESTEP_REPO_DIR))
        print("ACE-Step dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Failed to install ACE-Step dependencies: {e}", file=sys.stderr)
        return False


def verify_installation():
    """Verify that the ACE-Step checkout is present."""
    print("\nVerifying installation...")
    passed = ACESTEP_REPO_DIR.exists()
    print(("OK" if passed else "MISSING") + " ACE-Step repository")
    return passed


def main():
    """Main setup function."""
    print("=" * 60)
    print("ACE-Step Setup Script")
    print("=" * 60)
    print()

    project_root = Path(__file__).parent.parent
    os.chdir(project_root)

    success = True

    print("\n[1/3] Cloning ACE-Step repository...")
    if not clone_ace_step_repo():
        success = False

    print("\n[2/3] Installing ACE-Step dependencies...")
    if not install_ace_step_dependencies():
        success = False

    print("\n[3/3] Verifying installation...")
    if not verify_installation():
        success = False

    print("\n" + "=" * 60)
    if success:
        print("Setup completed successfully!")
        print("\nNext steps:")
        print("1. Run the API: python run_api.py")
        print("2. Open the Music page in the WebUI and generate your first track")
        print("3. Check the outputs/ directory for generated files")
    else:
        print("Setup completed with errors. Please review the messages above.")
        sys.exit(1)
    print("=" * 60)


if __name__ == "__main__":
    main()
