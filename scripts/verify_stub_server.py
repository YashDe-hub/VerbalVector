"""Run the real VerbalVector API with the paid services replaced by canned stubs.

For verifying a change by running the app (see .claude/skills/verify/SKILL.md) without
Deepgram or Gemini keys and without touching your real data:

    uv run python scripts/verify_stub_server.py make-audio /tmp/vv/talk.wav
    uv run python scripts/verify_stub_server.py serve --data-dir /tmp/vv/data
    uv run python scripts/verify_stub_server.py serve --data-dir /tmp/vv/data --fail-stage stt

What is real: FastAPI routes, upload handling, the analysis pipeline and its threads,
librosa/NLTK feature extraction, result files, ChromaDB storage and search, speaker-ID
enrollment (downloads the free SpeechBrain model on first use).
What is canned: Deepgram STT (a fixed transcript spread over the audio's duration), Gemini
feedback and RAG answers (text marked [VERIFY STUB]), Hume emotion (returns None, the
service's own "no scores" path). Live streaming (/api/stream) is refused with the app's own
STT-start error, without opening a connection; it needs a real Deepgram key.

.env is never loaded (load_dotenv is disabled before config imports) and keys are forced to
placeholders, so no real key is read and no paid API can be called. All data paths are
redirected into --data-dir, which must be outside the repository. Importing config still
creates its (git-ignored, empty if new) runtime directories in the repo.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Scripts run with scripts/ on sys.path; the app lives at the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

STUB_MARK = "[VERIFY STUB]"
PLACEHOLDER_KEY = "verify-stub-not-a-key"
KEY_VARS = ("DEEPGRAM_API_KEY", "GEMINI_API_KEY", "HUME_API_KEY")
FAIL_STAGES = ("stt", "llm")

# Includes fillers ("um", "like", "you know") so filler metrics are non-zero.
STUB_SENTENCES = (
    "So um today I want to walk you through the quarterly results.",
    "Revenue grew about twelve percent which is like better than we expected.",
    "You know the main driver was the new onboarding flow.",
    "Um we still have work to do on retention though.",
)

SetAttr = Callable[[object, str, Any], None]


def isolate_from_env() -> None:
    """Before config is imported: disable .env loading and set every API key to a placeholder."""
    if "config" in sys.modules:
        raise RuntimeError("isolate_from_env() must run before config is imported")
    import dotenv

    dotenv.load_dotenv = lambda *_args, **_kwargs: False  # config does `from dotenv import load_dotenv`
    for var in KEY_VARS:
        os.environ[var] = PLACEHOLDER_KEY


def check_data_dir(data_dir: Path) -> None:
    """Refuse a --data-dir inside the repository, where the real data and voiceprint live."""
    resolved = data_dir.resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise SystemExit(f"--data-dir must be outside the repository ({REPO_ROOT}); got {resolved}")


def canned_transcript(audio_path: str) -> dict[str, Any]:
    """A Deepgram-shaped result: STUB_SENTENCES spread evenly over the audio, two speakers."""
    import librosa

    duration = float(librosa.get_duration(path=audio_path))
    span = duration / len(STUB_SENTENCES)
    segments: list[dict[str, Any]] = []
    utterances: list[dict[str, Any]] = []
    for i, sentence in enumerate(STUB_SENTENCES):
        speaker = i % 2
        start = i * span
        end = start + span * 0.9  # leave a pause before the next turn
        words = sentence.split()
        step = (end - start) / len(words)
        for j, word in enumerate(words):
            segments.append(
                {
                    "word": word,
                    "start": start + j * step,
                    "end": start + (j + 1) * step,
                    "confidence": 0.99,
                    "speaker": speaker,
                }
            )
        utterances.append({"speaker": speaker, "text": sentence, "start": start, "end": end, "confidence": 0.99})
    return {
        "text": " ".join(STUB_SENTENCES),
        "language": "en",
        "segments": segments,
        "utterances": utterances,
        "speakers": [0, 1],
    }


def canned_feedback(**kwargs: Any) -> str:
    """Markdown feedback that echoes real computed features, so the UI shows real numbers."""
    features = kwargs.get("features") or {}
    wpm = features.get("words_per_minute", "n/a")
    who = kwargs.get("user_speaker")
    return (
        f"# {STUB_MARK} Feedback\n\n"
        "This text is canned by scripts/verify_stub_server.py; Gemini was not called.\n\n"
        "## Key Scores\n"
        f"- Words per minute (computed): {wpm}\n"
        f"- Coached speaker: {'Speaker ' + str(who) if who is not None else 'whole recording'}\n\n"
        "## Strengths\n- Clear structure.\n\n"
        "## Areas for Improvement\n- Fewer fillers.\n"
    )


def canned_rag_answer(query: str, context_chunks: list[dict[str, Any]]) -> dict[str, str]:
    return {"answer": f"{STUB_MARK} {len(context_chunks)} transcript excerpt(s) matched: {query!r}"}


def install_stubs(data_dir: Path, fail_stage: str | None = None, set_attr: SetAttr = setattr) -> None:
    """Redirect every data path into data_dir and replace the paid services.

    set_attr lets tests pass pytest's monkeypatch.setattr so everything is undone afterwards.
    Works whether or not api has already been imported.
    """
    import config

    paths = {
        "UPLOAD_DIR": data_dir / "uploads",
        "OUTPUT_DIR": data_dir / "analysis_output",
        "VECTOR_DB_DIR": data_dir / "vector_db",
        "STREAM_AUDIO_DIR": data_dir / "streams",
        "VOICE_PROFILE_DIR": data_dir / "voice_profile",
    }
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        set_attr(config, name, path)
    # config.SPEAKER_MODEL_CACHE_DIR stays shared: it is a downloaded model, not user data.

    from src.services import emotion, llm, stt
    from src.vector_store import manager

    set_attr(manager, "VECTOR_DB_PATH", str(paths["VECTOR_DB_DIR"]))
    set_attr(manager, "_chroma_client", None)
    set_attr(manager, "_collection_cache", {})

    set_attr(stt, "transcribe", (lambda _path: None) if fail_stage == "stt" else canned_transcript)
    set_attr(llm, "generate_feedback", (lambda **_kw: None) if fail_stage == "llm" else canned_feedback)
    set_attr(emotion, "analyze", lambda _path: None)

    import api  # raises in config.validate() unless keys are set (main() forces placeholders)
    from src.services.streaming_stt import StreamingSttError, StreamingTranscriber

    class OfflineStreamingTranscriber(StreamingTranscriber):
        async def start(self) -> None:
            raise StreamingSttError(f"{STUB_MARK} live streaming needs a real Deepgram key")

    set_attr(api, "UPLOAD_FOLDER", str(paths["UPLOAD_DIR"]))
    set_attr(api, "ANALYSIS_OUTPUT_FOLDER", str(paths["OUTPUT_DIR"]))
    set_attr(api, "STREAM_AUDIO_FOLDER", str(paths["STREAM_AUDIO_DIR"]))
    # api imported these names directly, so patch them on api itself.
    set_attr(api, "generate_rag_answer", canned_rag_answer)
    set_attr(api, "StreamingTranscriber", OfflineStreamingTranscriber)


VOICE_F0_HZ = (130.0, 210.0)  # speaker 0 low, speaker 1 high; turns alternate like canned_transcript


def make_audio(out: Path, seconds: float = 20.0, sr: int = 16000, only_speaker: int | None = None) -> Path:
    """Write a speech-like WAV: two harmonic 'voices' taking turns, with syllable rhythm and pauses.

    only_speaker writes a single voice throughout (enrollment audio for that speaker).
    """
    import numpy as np
    import soundfile as sf

    t = np.arange(int(seconds * sr)) / sr
    quarter = seconds / 4
    if only_speaker is None:
        f0 = np.where((t // quarter) % 2 == 0, VOICE_F0_HZ[0], VOICE_F0_HZ[1])
    else:
        f0 = np.full_like(t, VOICE_F0_HZ[only_speaker])
    f0 = f0 * (1 + 0.05 * np.sin(2 * np.pi * 0.7 * t))  # intonation
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voice = sum(np.sin(k * phase) / k for k in range(1, 8))
    syllables = 0.5 * (1 + np.sin(2 * np.pi * 4.0 * t)) ** 2  # ~4 syllables/s
    pauses = ((t % quarter) < quarter * 0.9).astype(float)  # gap at the end of each turn
    signal = 0.2 * voice * syllables * pauses
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, signal.astype(np.float32), sr)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    audio = sub.add_parser("make-audio", help="write a synthetic speech-like WAV")
    audio.add_argument("out", type=Path)
    audio.add_argument("--seconds", type=float, default=20.0)
    audio.add_argument("--only-speaker", type=int, choices=(0, 1), help="one voice only (for /api/enroll)")
    serve = sub.add_parser("serve", help="run the API with stubbed paid services")
    serve.add_argument("--data-dir", type=Path, required=True, help="where uploads/results/vector DB go")
    serve.add_argument("--port", type=int, help="default: config.API_PORT (5002 unless API_PORT is set)")
    serve.add_argument("--fail-stage", choices=FAIL_STAGES, help="make this stage return None")
    args = parser.parse_args(argv)

    if args.command == "make-audio":
        print(make_audio(args.out, args.seconds, only_speaker=args.only_speaker))
        return 0

    check_data_dir(args.data_dir)
    isolate_from_env()
    install_stubs(args.data_dir.resolve(), args.fail_stage)
    import uvicorn

    import api
    import config

    port = args.port or config.API_PORT
    print(f"{STUB_MARK} serving on http://127.0.0.1:{port}, data in {args.data_dir.resolve()}", flush=True)
    uvicorn.run(api.app, host="127.0.0.1", port=port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
