"""The verify stub server must keep matching the real services' contracts.

If a service signature or return shape changes (e.g. generate_feedback), the stubbed
upload below fails, so the verify skill cannot silently drift from the app.
"""

from unittest.mock import patch

import pytest
import pytest_asyncio
import soundfile as sf

from scripts import verify_stub_server as stub


@pytest.fixture
def audio(tmp_path):
    return stub.make_audio(tmp_path / "talk.wav", seconds=8.0)


@pytest_asyncio.fixture
async def make_client(tmp_path, monkeypatch):
    clients = []

    async def _make(fail_stage=None):
        with patch("config.validate"):
            # Import api BEFORE patching config, so monkeypatch restores api's real folder
            # constants rather than ones captured from the already-redirected config.
            import api

            stub.install_stubs(tmp_path / "data", fail_stage, set_attr=monkeypatch.setattr)
        from httpx import ASGITransport, AsyncClient

        client = AsyncClient(transport=ASGITransport(app=api.app), base_url="http://test")
        clients.append(client)
        return client

    yield _make
    for client in clients:
        await client.aclose()


def test_make_audio_writes_requested_duration(audio):
    info = sf.info(audio)
    assert info.samplerate == 16000
    assert info.duration == pytest.approx(8.0, abs=0.01)


def test_canned_transcript_spans_audio_with_two_speakers(audio):
    result = stub.canned_transcript(str(audio))
    assert result["speakers"] == [0, 1]
    assert [u["speaker"] for u in result["utterances"]] == [0, 1, 0, 1]
    assert result["segments"][-1]["end"] <= 8.0
    assert "um" in result["text"]


@pytest.mark.asyncio
async def test_stubbed_upload_runs_real_pipeline_into_data_dir(tmp_path, audio, make_client):
    client = await make_client()
    with audio.open("rb") as f:
        resp = await client.post("/api/upload", files={"file": ("talk.wav", f, "audio/wav")})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert stub.STUB_MARK in body["feedback"]
    assert isinstance(body["features"]["words_per_minute"], (int, float))
    assert str(body["features"]["words_per_minute"]) in body["feedback"]
    outputs = list((tmp_path / "data" / "analysis_output").iterdir())
    assert any(p.name.endswith("_feedback.txt") for p in outputs)

    sessions = (await client.get("/api/sessions")).json()["sessions"]
    assert len(sessions) == 1
    answer = (await client.post("/api/query", json={"query": "revenue growth"})).json()
    assert answer["answer"].startswith(stub.STUB_MARK)


@pytest.mark.asyncio
async def test_fail_stage_stt_surfaces_pipeline_failure(audio, make_client):
    client = await make_client(fail_stage="stt")
    with audio.open("rb") as f:
        resp = await client.post("/api/upload", files={"file": ("talk.wav", f, "audio/wav")})
    assert resp.status_code == 500
    assert resp.json()["detail"] == "Analysis failed. Check backend logs."


@pytest.mark.asyncio
async def test_live_streaming_is_refused_without_opening_a_connection(make_client):
    await make_client()
    import api

    transcriber = api.StreamingTranscriber(on_transcript=lambda *_: None)
    with pytest.raises(api.StreamingSttError, match="needs a real Deepgram key"):
        await transcriber.start()


@pytest.mark.parametrize("inside", [".", "data", "analysis_output/x"])
def test_data_dir_inside_repo_is_refused(inside):
    with pytest.raises(SystemExit, match="outside the repository"):
        stub.check_data_dir(stub.REPO_ROOT / inside)


def test_data_dir_outside_repo_is_accepted(tmp_path):
    stub.check_data_dir(tmp_path / "data")


def test_isolate_from_env_refuses_once_config_is_loaded():
    import config  # noqa: F401  (loaded, as in any process that already imported the app)

    with pytest.raises(RuntimeError, match="before config is imported"):
        stub.isolate_from_env()
