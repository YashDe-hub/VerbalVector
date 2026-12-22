# VerbalVector: AI-Powered Communication Analysis

VerbalVector is a web application that provides comprehensive feedback on verbal communication skills. Users upload or record audio, and the system analyses it through a pipeline of speech-to-text, feature extraction, vocal emotion analysis, and LLM-generated feedback.

## Current Stack

| Layer | Provider | Model |
|-------|----------|-------|
| STT | Deepgram | Nova-3 |
| LLM | Google Gemini | 2.5 Flash (native audio) |
| Emotion | Hume | Expression Measurement |
| Vector store | ChromaDB | Sentence Transformers |
| Backend | FastAPI + Uvicorn | — |
| Frontend | React + Vite | — |

## Getting Started

### Prerequisites

Supported platforms: macOS arm64 and Linux x86_64 (the only environments `uv.lock` resolves for).

- [uv](https://docs.astral.sh/uv/) 0.11 or newer (installs Python 3.13 from `.python-version`)
- Node.js 24 (pinned in `.nvmrc`; with nvm: `nvm install && nvm use`) and npm
- FFmpeg (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YashDe-hub/VerbalVector.git
cd VerbalVector

# 2. Install Python dependencies (creates .venv from the committed uv.lock;
#    --locked fails instead of re-locking if pyproject.toml has drifted)
uv sync --locked

# 3. Install frontend dependencies from the committed package-lock.json (Node 24)
nvm use
(cd frontend && npm ci)

# 4. Download test prerequisites (embedding model + NLTK data) once
uv run python scripts/prefetch_test_assets.py

# 5. Set up environment variables
cp .env.example .env  # then fill in your API keys
```

Required keys in `.env`:
- `DEEPGRAM_API_KEY` — speech-to-text
- `GEMINI_API_KEY` — LLM feedback
- `HUME_API_KEY` — vocal emotion analysis

### Running

```bash
# All pre-PR checks, the same ones CI runs (installs dependencies only when needed):
# backend tests + coverage floor, frontend typecheck + tests + coverage floor,
# dependency audits, and a gitleaks secret scan (skipped locally if gitleaks is absent).
scripts/check.sh                 # or one group: scripts/check.sh backend|frontend|audit|secrets

# Backend (http://localhost:5002, API docs at /docs)
uv run python api.py

# Frontend (http://localhost:5173)
cd frontend && npm run dev
```

To try a change end to end without API keys or your real data, run the API with the paid
services stubbed: `uv run python scripts/verify_stub_server.py serve --data-dir <scratch dir>`.
`.claude/skills/verify/SKILL.md` has the full headless walkthrough (test audio, a scripted
browser upload with a screenshot, failure cases, and what still needs a real-key smoke test).

## Pipeline Architecture

```
Audio file (upload or record)
  │
  ├── src/services/stt.py            → Deepgram Nova-3: transcript + word timestamps
  ├── src/features/audio_features.py → Librosa: pitch, volume, WPM, pauses
  ├── src/features/text_features.py  → NLTK: filler words, readability, vocabulary
  ├── src/services/emotion.py        → Hume: vocal emotion scores (non-fatal)
  │
  └── src/services/llm.py            → Gemini 2.5 Flash (raw audio + all features)
                                       → Markdown feedback string
```

Feature extraction and vector storage run in parallel threads via `analysis_pipeline.py`. Vector storage (ChromaDB) is optional — the pipeline continues if it fails.

## Known Limitations

- `/api/query` is a stub — RAG retrieval is not yet implemented

## Common Issues

- Missing `.env` → `config.validate()` raises `EnvironmentError` with a clear message listing missing keys
- Audio must be a supported format (mp3, wav, m4a, flac, etc.)
- Frontend expects backend on port 5002 with CORS enabled

## License

MIT License
