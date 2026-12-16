"""Load-test smoke: 2 concurrent simulated calls (loadtest harness) against a real uvicorn server in mock
mode (mock ASR / LLM / TTS, energy VAD), streaming audio at real-time pace. No models, no keys."""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import soundfile as sf
import uvicorn

from loadtest.run import level_summary, run_level
from tests.audio_utils import SR, concat, silence, speech
from tests.conftest import make_settings
from voiceagent.server import create_app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_two_concurrent_calls_mock_mode(tmp_path):
    settings = make_settings(
        tmp_path,
        **{"tts.mock_ms_per_char": 2.0, "silence.still_there_s": 30, "silence.hangup_s": 30},
    )
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    t0 = time.time()
    while not server.started and time.time() - t0 < 30:
        time.sleep(0.05)
    assert server.started
    try:
        wav = tmp_path / "q.wav"
        sf.write(wav, concat(silence(300), speech(900), silence(100)), SR, subtype="PCM_16")
        clips = [{"id": "tone", "wav": str(wav), "speech_end_s": 1.2, "text": "tone"}]
        t1 = time.time()
        calls = asyncio.run(run_level(f"ws://127.0.0.1:{port}/ws", 2, clips, 2, 0, "smoke"))
        s = level_summary(calls, [], time.time() - t1)
    finally:
        server.should_exit = True
        thread.join(15)
    assert s["sessions"] == 2 and s["busy_rejected"] == 0
    assert s["turns"] == 4 and s["turns_ok"] == 4, s["errors"]
    assert s["error_rate_turns"] == 0.0
    assert s["v2v_ms"]["n"] == 4 and s["v2v_ms"]["p50"] > 0
    assert s["routes"] == {"answer": 4}
