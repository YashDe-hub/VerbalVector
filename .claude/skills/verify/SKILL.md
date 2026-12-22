---
name: verify
description: Verify a VerbalVector change by running the real app (API + frontend) the way a user would, headless, with test data and no paid API keys. Use after changing api.py, src/, config.py or frontend/src, before calling the work done or opening a PR.
---

# Verify a change by running the app

Unit tests prove functions; this proves the app. Run the part you changed through the real
HTTP API and the real UI, try one thing that should fail, and paste the evidence.

**Paid services are stubbed.** `scripts/verify_stub_server.py serve` runs the real API but
replaces Deepgram STT, Gemini feedback/RAG and Hume emotion with canned stubs, and refuses
live streaming before any connection opens. It disables `.env` loading and forces
placeholder keys before config loads, so no real key is read and no paid API is called.
Everything else is real: routes, upload handling, the pipeline and its threads, librosa/NLTK
metrics, result files, ChromaDB storage and search, SpeechBrain speaker ID (free model,
downloaded on first use).

**Never use your real data.** Always pass a throwaway `--data-dir` outside the repository
(the stub refuses one inside it). Uploads, results, the vector DB and the voice profile go
there, so your recordings, history and voiceprint are untouched. Importing config still
creates its empty, git-ignored runtime folders in the repo if missing. Never print `.env`.

## 0. Static checks first

```bash
scripts/check.sh            # must end "All checks passed" (or only secrets SKIPPED locally)
```

## 1. One-time setup

```bash
uv sync --locked && (cd frontend && npm ci)       # check.sh already did this
uv run --with playwright==1.58.0 playwright install chromium   # headless browser, ~90 MB once
```

Playwright is an ephemeral overlay (`--with`), not a project dependency; keep the version
pinned here.

## 2. Test data and servers

Use a scratch directory outside the repo (e.g. the session scratchpad) as `$V`.

```bash
V=<scratch dir>; mkdir -p "$V"
uv run python scripts/verify_stub_server.py make-audio "$V/talk.wav"                   # 20 s, two voices taking turns
uv run python scripts/verify_stub_server.py make-audio "$V/me.wav" --only-speaker 0 --seconds 12   # enrollment voice

uv run python scripts/verify_stub_server.py serve --data-dir "$V/data" > "$V/api.log" 2>&1 &
(cd frontend && npx vite --port 5173 --strictPort > "$V/vite.log" 2>&1 &)
for i in $(seq 1 60); do curl -sf localhost:5002/ >/dev/null && curl -sf localhost:5173/ >/dev/null && break; sleep 1; done
curl -s localhost:5002/            # {"status":"VerbalVector Backend is running!"}
```

The API listens on 5002 and the frontend on 5173 (the defaults in `config.py` and
`frontend/src/api.ts`). If a port is already taken before you start, something else is
running there: start the stub with another `--port` and Vite with `VITE_API_URL=http://localhost:<port>` and
another `--port` (CORS allows only `http://localhost:5173` unless `CORS_ALLOWED_ORIGINS` is set);
don't kill what you didn't start.
To stop the servers you started, kill whatever listens on their ports (the `uv run` wrapper
PID from `$!` may not forward the signal):

```bash
stop_api()  { kill $(lsof -ti tcp:5002 -sTCP:LISTEN); }
stop_vite() { kill $(lsof -ti tcp:5173 -sTCP:LISTEN); }
```

## 3. Exercise what changed

Pick the rows your change touches; run the main upload path every time.

| Changed | Run | Expect |
|---|---|---|
| Upload, pipeline, metrics, results UI | `uv run --with playwright==1.58.0 python scripts/verify_ui.py "$V/talk.wav" --shot "$V/result.png"` | exit 0, `outcome: result`; text shows `[VERIFY STUB] Feedback`, real WPM / filler counts, a 4-line two-speaker transcript |
| API only | `curl -s -F file=@"$V/talk.wav" localhost:5002/api/upload` | 200 JSON with `transcript`, `features`, `feedback` |
| History / vector store | `curl -s localhost:5002/api/sessions` | one entry per upload, `chunk_count` > 0 |
| Ask (RAG) | `curl -s -X POST localhost:5002/api/query -H 'content-type: application/json' -d '{"query":"revenue"}'` | `answer` starts `[VERIFY STUB]`, `sources` are real transcript chunks |
| Live streaming (error path only) | the snippet below | prints `session_started`, then a fatal `error` frame containing `needs a real Deepgram key`, then the socket closes; no Deepgram connection is opened |
asyncio.run(m())'` | an `error` message containing `needs a real Deepgram key`; no outbound connection |
| Speaker ID / wearer focus | `curl -s -F file=@"$V/me.wav" localhost:5002/api/enroll`, then upload `talk.wav` | `transcript.speaker_attribution.user_speaker == 0` (confidence ≈ 0.97), feedback says "Coached speaker: Speaker 0"; `DELETE /api/enroll` → 204 |

```bash
uv run python - <<'PY'
import asyncio, json, websockets
async def main():
    async with websockets.connect("ws://127.0.0.1:5002/api/stream") as ws:
        await ws.send(json.dumps({"type": "init", "session_label": "verify"}))
        async for frame in ws:
            print(frame)
asyncio.run(main())
PY
```

Then look at the screenshot (open the PNG with your image-reading tool) and check the part
you changed is visibly right, not just present.

## 4. Try something that should fail

At least one, matching the change:

```bash
echo hi > "$V/notes.txt"
curl -s -w ' HTTP %{http_code}\n' -F file=@"$V/notes.txt" localhost:5002/api/upload   # 400 Unsupported file type

# A pipeline-fatal stage: restart the API with a failing stub (stt or llm)
stop_api; sleep 1
uv run python scripts/verify_stub_server.py serve --data-dir "$V/data" --fail-stage stt > "$V/api-fail.log" 2>&1 &
uv run --with playwright==1.58.0 python scripts/verify_ui.py "$V/talk.wav" --shot "$V/fail.png" --expect error
# exit 0, "outcome: error — Error: ..."; the API log names the failed stage
```

`verify_ui.py` exits 1 whenever the page does not reach the `--expect`ed outcome, so it
doubles as an assertion.

## 5. Report and clean up

Paste into the PR or your reply: the commands, their output (HTTP codes, the `outcome:`
lines, the relevant JSON fields), and the screenshot path(s). Then `stop_api; stop_vite`
and delete `$V`.

## What this cannot verify (say so in the report)

- **Real transcription and diarization quality** (Deepgram): the transcript is canned.
- **Real feedback content, model routing and prompt changes** (Gemini): the feedback is
  canned; a prompt change shows up only in unit tests.
- **Live streaming** (`/api/stream`, the Record button's live mode): needs a Deepgram key;
  the stub refuses it at STT start, so only the error path is checkable.
- **Microphone recording in the browser**: headless Chromium has no microphone.
- **Speaker ID on real voices**: the synthetic voices only prove the plumbing.

Those need a real-key smoke test, which only the user runs, in their own checkout with
their `.env`. When your change touches them, say that the smoke test is still needed and
what to look at.
