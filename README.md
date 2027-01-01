# AudioMesh

A FastAPI + React project for generating speech, managing voices, and producing multi-voice podcasts. Speech synthesis and custom-voice cloning use **Qwen3-TTS**.

## Overview

- **Qwen3-TTS**: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) for voice cloning and built-in speakers. No separate repo clone; install `pip install qwen-tts` and use.

## Features

- Multi-speaker voice generation with Qwen3-TTS
- Built-in default voices (Alice, Frank, Mary, Carter, Maya) and custom voice cloning
- Support for English and other languages (Qwen3-TTS: Chinese, Japanese, Korean, etc.)
- Music generation with ACE-Step (custom prompts, lyrics-assisted mode, presets, and history)
- Transcript service for meetings, calls, voice memos, and interviews
- GPU acceleration (CUDA) recommended
- FastAPI backend with a web UI (React + TypeScript)
- ChatGPT remote MCP server (`/mcp`) with OAuth 2.1, signed MP3 links, and a voice allowlist. See [docs/CHATGPT_MCP.md](docs/CHATGPT_MCP.md).

## Screenshots

The web UI covers speech generation, voice management, music, podcasts, and audio tools. Images live in `docs/screenshots/`.

### Generate speech

Enter text, pick speakers or custom voices, and generate audio via `POST /api/v1/speech/generate`.

![Generate speech](docs/screenshots/AudioMesh-GenerateSpeech.png)

### Create voice

Create custom voices from uploaded audio or clips (`POST /api/v1/voices`, profile and keyword tooling on the Voices page).

![Create voice](docs/screenshots/AudioMesh-CreateVoice.png)

### Music

ACE-Step music generation with prompts, lyrics assistance, presets, and history (`/api/v1/music/*`).

![Music generation](docs/screenshots/AudioMesh-Music.png)

### Podcast

Generate scripts from URLs and produce multi-voice podcast audio; browse the podcast library (`/api/v1/podcast/*`, `/api/v1/podcasts`).

![Podcast](docs/screenshots/AudioMesh-Podcast.png)

### Ad Scanner

Upload podcast audio to detect ad segments, then export a clean MP3 or ads-only cut (`/api/v1/audio-tools/podcast/scan-ads` and related endpoints).

![Ad Scanner](docs/screenshots/AudioMesh-AdScanner.png)

## Prerequisites

- Python 3.11 or 3.12 (3.12 recommended for Qwen3-TTS)
- Git
- CUDA-capable GPU (recommended)
- At least 8GB RAM
- ~6GB disk space for models

## Quick Start

### 1. Clone this repository

```bash
git clone <your-repo-url>
cd AudioMesh
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs `qwen-tts` and `soundfile`. Model weights download on first use.

Offline hosts (`HF_HUB_OFFLINE=1`) should already have the Qwen3-TTS snapshots in the Hugging Face cache. The server resolves a cached Hub id to that local snapshot automatically. If a load still fails, set `QWEN_TTS_BASE_MODEL`, `QWEN_TTS_CUSTOM_VOICE_MODEL`, and `QWEN_TTS_VOICE_DESIGN_MODEL` to the snapshot directories.

### 4. Provision ACE-Step (Music only)

If you use the Music feature, clone ACE-Step and install its dependencies:

```bash
python scripts/setup_acestep.py
```

If you only use Qwen3-TTS speech, this step is optional.

### 5. Existing custom voices

Voices already stored under `custom_voices/` keep working with Qwen3-TTS. Each voice folder needs `combined.wav`, and `voice_metadata.json` keeps names, descriptions, language, gender, profiles, and transcripts.

Optional sidecar migration (dry-run by default; writes new `qwen3/` files only):

```bash
python scripts/migrate_custom_voices_qwen3.py
python scripts/migrate_custom_voices_qwen3.py --apply
```

### 6. Run the test script

```bash
python tests/test_voice_generation.py
```

Or with speakers:

```bash
python tests/test_voice_generation.py Alice Frank
```

Default voices (Qwen3 CustomVoice): Alice, Frank, Mary, Carter, Maya. Custom voices can be created from audio in the web UI. Generated audio is in `outputs/`.

## Project Structure

```
AudioMesh/
├── apps/backend/            # FastAPI control plane (`audiomesh` package)
├── apps/web-ui/             # React + TypeScript web UI
├── apps/docs-site/          # Docusaurus docs
├── packages/shared/         # Shared TypeScript types
├── services/ml-tts/         # Qwen3-TTS worker
├── services/ml-music/       # ACE-Step worker
├── services/ml-asr/         # WhisperX / pyannote worker
├── services/audio-mix/      # CPU mix worker
├── tests/
├── scripts/
│   ├── setup_acestep.py
│   └── migrate_custom_voices_qwen3.py
├── docs/
├── docker-compose.yml
├── docker-compose.prod.yml
└── custom_voices/           # Custom clone references and metadata (gitignored)
```

## Models Utilized

| Area | Models / components |
| ---- | ------------------- |
| **TTS** | Qwen3-TTS: `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (`QWEN_TTS_*`). |
| **Music** | ACE-Step runtime (`ACESTEP_CONFIG_PATH=acestep-v15-turbo`, `ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-0.6B`). Optional Ollama prompt refinement (`OLLAMA_*`, default `llama3.2`). Model defaults come from `.env`, and runtime selection can be changed in Settings. |
| **Transcripts** | Whisper (`TRANSCRIPT_WHISPER_MODEL`, default `large-v3`) with speaker analysis tooling, plus configurable LLM analysis (`LLM_PROVIDER`, `LLM_MODEL`). |
| **Podcast / lyrics** | Ollama for podcast script and lyric/caption assistance (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`). |
| **Voice profiles** | Ollama-assisted profile analysis and keyword enrichment (`OLLAMA_*`). |

For full setup and API details, see `docs/SETUP.md` and `docs/API.md`.

## Usage

### Generating Voice from Text

Use the web UI Generate page, or `POST /api/v1/speech/generate` with a transcript:

```
Speaker 1: Your text here.
Speaker 2: Response text here.
Speaker 1: More dialogue.
```

Speakers may be built-in names (`Alice`, `Frank`) or custom voice ids / names from `custom_voices/`.

### Custom Transcripts

Edit `tests/sample_transcript.txt` or create your own transcript file following the format above.

## Troubleshooting

### FlashAttention2 Warning

If you see a warning about FlashAttention2 not being installed, this is normal and not an error. The model will automatically use SDPA (scaled dot product attention) instead, which works fine. FlashAttention2 is optional and provides faster inference. To install it (optional):

```bash
pip install flash-attn --no-build-isolation
```

### CUDA Out of Memory

- Reduce the length of your input text
- Use a smaller batch size if the script supports it
- Close other GPU-intensive applications

### Model Not Found

Qwen3-TTS weights download on first speech request. For Music, run the ACE-Step setup script again:
```bash
python scripts/setup_acestep.py
```

If the Music page shows `ACE-Step Not Configured`, ensure the setup script completed successfully and that `ACESTEP_REPO_DIR` points to the cloned ACE-Step folder.

### ACE-Step model selection

- Open **Settings -> ACE-Step Music Configuration** to choose the global DiT and LM model pair used by both Music generation and podcast production CUE music.
- If ACE-Step is currently running, saving new model settings stops the subprocess and applies the new model selection on the next music request.
- Missing model weights are auto-downloaded by ACE-Step on first use.

### Slow Generation

- Ensure you're using a GPU runtime (CUDA)
- Check GPU availability: `python -c "import torch; print(torch.cuda.is_available())"`
- CPU generation is significantly slower

### Missing Voices

The script will list available voices on startup. Use the exact names shown (e.g., "Alice", "Frank", not "en-Alice_woman").

## Running the API

After installing dependencies, you can run the API server in several ways:

### Option 1: Using the run script (recommended)
```bash
python run_api.py
```

### Option 2: Using uvicorn directly
```bash
PYTHONPATH=src uvicorn audiomesh.main:app --host 0.0.0.0 --port 8000 --reload
```

### Option 3: Using Python module
```bash
PYTHONPATH=src python -m audiomesh.main
```

Once running, access:
- API Documentation: http://localhost:8000/docs
- Health Check: http://localhost:8000/health
- API Root: http://localhost:8000/

## Running the Web UI

The frontend lives in `apps/web-ui/`. See `apps/web-ui/README.md` for setup, development, and build instructions.

## API Endpoints

- Full API reference: `docs/API.md`

### Speech

- `POST /api/v1/speech/generate` - Generate speech from text
- `GET /api/v1/speech/download/{filename}` - Download generated audio

### Voices

- `GET /api/v1/voices` - List all voices (default + custom)
- `POST /api/v1/voices` - Create custom voice (multipart: `audio_files`[])
- `POST /api/v1/voices/from-audio-clips` - Create custom voice from multiple clips within a single uploaded file
- `PUT /api/v1/voices/{voice_id}` - Update a voice (name/description)
- `DELETE /api/v1/voices/{voice_id}` - Delete custom voice

### Voice profiles

- `POST /api/v1/voices/profile/analyze-audio` - Analyze an audio file and derive a style profile (Ollama-assisted)
- `GET /api/v1/voices/{voice_id}/profile` - Get voice profile
- `POST /api/v1/voices/{voice_id}/profile` - Create/update voice profile
- `PUT /api/v1/voices/{voice_id}/profile` - Apply a full voice profile payload to a voice
- `PUT /api/v1/voices/{voice_id}/profile/keywords` - Update profile keywords and re-profile
- `POST /api/v1/voices/{voice_id}/profile/generate` - Force profile generation

### Transcripts

- `POST /api/v1/transcripts/upload` - Upload audio and start transcript pipeline
- `GET /api/v1/transcripts/{transcript_id}/status` - Poll transcript progress
- `GET /api/v1/transcripts/{transcript_id}` - Get transcript, speakers, and analysis
- `PATCH /api/v1/transcripts/{transcript_id}/speakers` - Label speakers and trigger analysis
- `GET /api/v1/transcripts/{transcript_id}/speakers/{speaker_id}/audio` - Download extracted speaker audio
- `POST /api/v1/transcripts/{transcript_id}/speakers/{speaker_id}/add-to-library` - Create voice from extracted speaker audio
- `GET /api/v1/transcripts/{transcript_id}/report` - Download report (`pdf`, `json`, `markdown`)
- `GET /api/v1/transcripts` - List transcripts
- `DELETE /api/v1/transcripts/{transcript_id}` - Delete transcript and files

### Music

- `POST /api/v1/music/generate` - Submit custom music generation task
- `POST /api/v1/music/simple-generate` - Generate from a description-driven prompt
- `POST /api/v1/music/generate-lyrics` - Generate lyrics/caption with Ollama assistance
- `GET /api/v1/music/status/{task_id}` - Poll task status and output files
- `GET /api/v1/music/download/{filename}` - Download generated audio
- `GET /api/v1/music/health` - Check ACE-Step runtime readiness
- `GET /api/v1/music/presets` - List saved presets
- `POST /api/v1/music/presets` - Create preset
- `PUT /api/v1/music/presets/{preset_id}` - Update preset
- `DELETE /api/v1/music/presets/{preset_id}` - Delete preset
- `GET /api/v1/music/history` - List generation history
- `GET /api/v1/music/history/{history_id}` - Get one history item
- `DELETE /api/v1/music/history/{history_id}` - Delete history item

### Settings

- `GET /api/v1/settings/acestep` - Get current effective ACE-Step runtime model settings
- `PUT /api/v1/settings/acestep` - Update ACE-Step runtime model settings (global backend default)
- `GET /api/v1/settings/acestep/models` - List supported ACE-Step DiT and LM model IDs

### Audio tools

- `POST /api/v1/audio-tools/podcast/scan-ads` - Upload podcast audio; queue ad detection (`202`)
- `GET /api/v1/audio-tools/podcast/scan-ads/{job_id}/status` - Poll ad scan job
- `POST /api/v1/audio-tools/podcast/export` - Export clean or ads-only MP3 from a completed scan
- `GET /api/v1/audio-tools/podcast/download/{filename}` - Download exported MP3
- `POST /api/v1/audio-tools/isolate-speakers` - Upload audio; queue speaker isolation / clip extraction (`202`)
- `GET /api/v1/audio-tools/isolate-speakers/{job_id}/status` - Poll isolation job; includes per-speaker clips when complete
- `GET /api/v1/audio-tools/isolate-speakers/clip/{job_id}/{filename}` - Stream or download one isolation clip
- `POST /api/v1/audio-tools/isolate-speakers/create-voice` - Create a custom voice from one isolation clip

### Transcript Worker Environment (recommended)

To avoid dependency conflicts between TTS backends and transcript libraries, run transcript processing in a separate Python environment:

```bash
python -m venv .venv-transcripts
source .venv-transcripts/bin/activate
pip install -r requirements-transcripts.txt
```

Set runtime mode in `.env`:

```bash
TRANSCRIPT_PROCESSOR_MODE=subprocess
TRANSCRIPT_WORKER_PYTHON=.venv-transcripts/bin/python
```

With this setup, the API process remains on your main `.venv` dependencies, while transcript jobs run in the dedicated worker environment.

### Podcast generation + library

- `POST /api/v1/podcast/generate-script` - Generate a script from an article URL (Ollama-assisted)
- `POST /api/v1/podcast/generate` - Generate podcast audio from a script
- `GET /api/v1/podcast/download/{filename}` - Download generated podcast audio (filename-based)
- `GET /api/v1/podcasts` - List/search saved podcasts
- `GET /api/v1/podcasts/{podcast_id}` - Get podcast metadata (and script, if available)
- `GET /api/v1/podcasts/{podcast_id}/download` - Download saved podcast audio (id-based)
- `DELETE /api/v1/podcasts/{podcast_id}` - Delete saved podcast

### Auth and rate limiting

Authentication and rate limiting are configured via environment variables:

- `API_KEY`: if set, clients must send `X-API-Key: <key>` or a valid web UI session cookie (docs/openapi/health are exempt).
- `WEB_UI_USERNAME` / `WEB_UI_PASSWORD`: credentials for `POST /api/v1/auth/login`. A successful login sets an HttpOnly `audiomesh_session` cookie.
- `RATE_LIMIT_PER_MINUTE`: per-key limit (default `100`), returned via `X-RateLimit-*` headers.

When the API requires authentication, the web UI shows a sign-in screen on first load and whenever a request returns 401. After a successful sign-in, the page the user was viewing reloads its data. Sign out from the navigation bar or Settings. Session cookies and passwords are not stored in localStorage.

See the interactive API documentation at `/docs` for detailed request/response schemas.

## Future Development

This project structure is designed to support:

- **API Development**: REST API endpoints in `apps/backend/audiomesh/`
- **Web Interface**: Build a frontend for voice generation
- **Testing**: Expand test suite in `tests/`
- **Documentation**: Add API documentation in `docs/`

## Resources

- [Qwen3-TTS GitHub](https://github.com/QwenLM/Qwen3-TTS)
- [ACE-Step GitHub](https://github.com/ace-step/ACE-Step-1.5)

## License

This repository is licensed under the MIT License. See `LICENSE`.

AudioMesh integrates with third-party software and models (for example Qwen3-TTS, ACE-Step, and models downloaded from Hugging Face) which are governed by their own licenses and terms. Review the upstream projects for details.

## Disclaimer

AudioMesh is intended for research and development purposes. Please use responsibly and in compliance with all applicable laws and regulations. Always disclose the use of AI when sharing AI-generated content.
