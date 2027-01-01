#!/usr/bin/env python3
"""Run the AudioMesh FastAPI control plane."""
import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.resolve()
backend_path = project_root / "apps" / "backend"
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))
os.environ["PYTHONPATH"] = str(backend_path) + os.pathsep + os.environ.get("PYTHONPATH", "")

if __name__ == "__main__":
    import uvicorn
    from audiomesh.config import config

    uvicorn.run(
        "audiomesh.main:app",
        host=config.HOST,
        port=config.PORT,
        reload=True,
        reload_dirs=[str(backend_path)],
    )
