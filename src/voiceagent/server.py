"""FastAPI server: WebSocket calls at /ws, the browser client at /, /health, /metrics and memory controls.

Run: python -m voiceagent.server   (or: make run)
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST

from voiceagent import __version__
from voiceagent.asr.faster_whisper_asr import make_asr
from voiceagent.audio.vad import make_vad
from voiceagent.config import ROOT, Settings, load_dotenv_file, load_settings
from voiceagent.factory import build_agent, build_input_guard
from voiceagent.llm.router import warm_router
from voiceagent.logs import setup_logging
from voiceagent.metrics import JsonlLog, LoopLagProbe, Metrics
from voiceagent.session import USER_ID_RE, CallSession, Services, build_fixed_audio
from voiceagent.state.memory import MemoryManager
from voiceagent.state.redis_store import make_store
from voiceagent.transport.websocket import WebSocketTransport
from voiceagent.tts.mock_tts import make_tts

log = logging.getLogger("voiceagent.server")
WEB = ROOT / "web"


async def build_services(settings: Settings) -> Services:
    t0 = time.perf_counter()
    srv = settings.server
    agent = build_agent(settings, executor=ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag"))
    asr = make_asr(settings.asr)
    tts = make_tts(settings.tts, ROOT)
    store = make_store(settings)
    memory = MemoryManager(store, settings, build_input_guard(settings), agent.router)
    await memory.start()
    metrics = Metrics()
    asr_pool = ThreadPoolExecutor(max_workers=srv.asr_workers, thread_name_prefix="asr")
    tts_pool = ThreadPoolExecutor(max_workers=srv.tts_workers, thread_name_prefix="tts")
    vad_cfg = settings.vad

    def vad_factory():
        return make_vad(vad_cfg.backend, vad_cfg.model_path)

    mcfg = settings.metrics
    svc = Services(
        settings=settings,
        agent=agent,
        asr=asr,
        tts=tts,
        vad_factory=vad_factory,
        memory=memory,
        metrics=metrics,
        asr_pool=asr_pool,
        tts_pool=tts_pool,
        turn_log=JsonlLog(settings.path(mcfg.turn_log) if mcfg.turn_log else None),
        call_log=JsonlLog(settings.path(mcfg.call_log) if mcfg.call_log else None),
    )
    loop = asyncio.get_running_loop()
    # Warm-up: one pass through each model so the first caller does not pay load time.
    await loop.run_in_executor(asr_pool, asr.warmup)
    await loop.run_in_executor(tts_pool, tts.warmup)
    await loop.run_in_executor(None, agent.retriever.retrieve, "recharge plan price")
    vad_factory().prob(np.zeros(512, dtype=np.float32))
    svc.fixed_audio = await build_fixed_audio(tts, agent.replies, tts_pool)
    log.info(
        "services ready in %.1fs: asr=%s tts=%s llm=%s state=%s",
        time.perf_counter() - t0, asr.model, tts.name, agent.router.label, store.backend,
    )  # fmt: skip
    return svc


async def warm_llm(svc: Services) -> None:
    """Load the LLM (Ollama keeps it in memory afterwards). Failures only mean a slower first turn."""
    await warm_router(svc.agent.router, 120.0)


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        s = settings or load_settings()
        svc = await build_services(s)
        app.state.svc = svc
        app.state.started = time.time()
        probe = LoopLagProbe(svc.metrics)
        probe.start()
        app.state.probe = probe
        app.state.llm_warm = svc.spawn(warm_llm(svc), "warm-llm")
        try:
            yield
        finally:
            for sess in list(svc.sessions.values()):
                sess.end("server_shutdown")
            await asyncio.sleep(0)
            pending = list(svc.background)
            if pending:
                await asyncio.wait(pending, timeout=5)
            await probe.stop()
            await svc.memory.stop()
            await svc.memory.store.close()
            svc.asr_pool.shutdown(wait=False, cancel_futures=True)
            svc.tts_pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Zyntel voice agent", version=__version__, lifespan=lifespan)

    @app.websocket("/ws")
    async def ws_call(ws: WebSocket) -> None:
        await ws.accept()
        session = CallSession(app.state.svc, WebSocketTransport(ws))
        await session.run()

    @app.get("/health")
    async def health() -> JSONResponse:
        svc: Services = app.state.svc
        s = svc.settings
        router = svc.agent.router.status()
        mem = svc.memory.status()
        try:
            store_ok = await asyncio.wait_for(svc.memory.store.ping(), 1.0)
        except Exception:  # noqa: BLE001
            store_ok = False
        degraded = []
        if router["degraded"]:
            degraded.append("llm_fallback")
        if mem["state"] == "degraded" or not store_ok:
            degraded.append("state_store")
        if svc.asr.name == "mock" or svc.tts.name == "mock":
            degraded.append("mock_audio_models")
        body = {
            "status": "degraded" if degraded else "ok",
            "degraded": degraded,
            "version": __version__,
            "uptime_s": round(time.time() - app.state.started, 1),
            "llm": router,
            "state": {**mem, "store_ping": store_ok},
            "memory_enabled": s.memory.enabled,
            "sessions": {"active": len(svc.sessions), "max": s.server.max_sessions},
            "models": {
                "vad": s.vad.backend,
                "asr": f"{svc.asr.name}:{svc.asr.model}",
                "tts": svc.tts.name,
                "embedder": s.rag.embedder,
                "reranker": s.rag.reranker if s.rag.mode == "hybrid_rerank" else None,
                "retrieval_mode": s.rag.mode,
            },
            "guards": {
                k: getattr(s.guardrails, k)
                for k in ("input_guard", "kb_guard", "output_guard", "model_check")
            },
            "routing": s.routing.model_dump(),
            "audio": {
                "vad": s.vad.model_dump(),
                "barge_in": s.barge_in.model_dump(),
                "asr": s.asr.model_dump(),
            },
            "event_loop_lag_ms": round(app.state.probe.samples[-1] * 1000, 2)
            if app.state.probe.samples
            else None,
        }
        return JSONResponse(body)

    @app.get("/metrics")
    async def metrics() -> Response:
        svc: Services = app.state.svc
        mem = svc.memory.status()
        svc.metrics.state_queue.set(mem["queue_depth"])
        svc.metrics.state_degraded.set(1 if mem["state"] == "degraded" else 0)
        return Response(svc.metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/users/{user_id}/memory")
    async def get_memory(user_id: str) -> JSONResponse:
        if not USER_ID_RE.match(user_id):
            raise HTTPException(400, "bad user_id")
        svc: Services = app.state.svc
        try:
            items = await svc.memory.store.get_summaries(user_id, svc.settings.memory.max_summaries_per_user)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, "state store unavailable") from e
        return JSONResponse({"user_id": user_id, "summaries": [i.to_dict() for i in items]})

    @app.delete("/users/{user_id}/memory")
    async def delete_memory(user_id: str) -> JSONResponse:
        if not USER_ID_RE.match(user_id):
            raise HTTPException(400, "bad user_id")
        svc: Services = app.state.svc
        try:
            n = await svc.memory.forget(user_id)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, "state store unavailable") from e
        for sess in svc.sessions.values():
            if sess.user_id == user_id and sess.ctx is not None:
                sess.ctx.past = []
        return JSONResponse({"user_id": user_id, "deleted": n})

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB / "index.html")

    if WEB.exists():
        app.mount("/web", StaticFiles(directory=WEB), name="web")
    return app


def main() -> None:
    import uvicorn

    setup_logging()
    load_dotenv_file()
    settings = load_settings()
    uvicorn.run(create_app(settings), host=settings.server.host, port=settings.server.port, log_level="info")


if __name__ == "__main__":
    main()
