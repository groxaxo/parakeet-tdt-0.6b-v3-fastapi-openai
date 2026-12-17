"""FastAPI application factory and resource lifespan."""
from __future__ import annotations

import asyncio
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from .batchworker import build_worker
from .config import API_KEY, AUDIO_WORKERS, DEFAULT_MODEL, logger
from .model import get_model, load_model
from .routes import router


def _shutdown_pool(pool: ThreadPoolExecutor) -> None:
    pool.shutdown(wait=True, cancel_futures=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ready = False
    app.state.worker = None
    app.state.audio_pool = ThreadPoolExecutor(
        max_workers=AUDIO_WORKERS, thread_name_prefix="audio"
    )
    try:
        logger.info("Lifespan startup: loading default model")
        await asyncio.to_thread(load_model, DEFAULT_MODEL)
        app.state.worker = build_worker(get_model)
        await app.state.worker.start()
        app.state.ready = True
        logger.info("Service ready")
        yield
    finally:
        app.state.ready = False
        logger.info("Lifespan shutdown")
        if app.state.worker is not None:
            await app.state.worker.stop()
        await asyncio.to_thread(_shutdown_pool, app.state.audio_pool)

_AUTH_EXEMPT = {"/health", "/healthz"}

def create_app() -> FastAPI:
    app = FastAPI(
        title="Parakeet TDT 0.6B v3 (optimized)",
        version="1.1.0",
        description=(
            "High-throughput OpenAI-compatible ASR service for "
            "Parakeet TDT 0.6B v3."
        ),
        lifespan=lifespan,
    )
    if API_KEY:
        @app.middleware("http")
        async def _require_api_key(request: Request, call_next):
            if request.url.path not in _AUTH_EXEMPT:
                supplied = request.headers.get("authorization", "")
                # Accept "Bearer <key>", "bearer <key>", or a bare "<key>".
                token = supplied.split(None, 1)[1].strip() if supplied[:6].lower() == "bearer " else supplied.strip()
                if not secrets.compare_digest(token.encode(), API_KEY.encode()):
                    return JSONResponse(
                        {
                            "error": {
                                "message": "Invalid API key",
                                "type": "invalid_request_error",
                                "param": None,
                                "code": "invalid_api_key",
                             }
                        },
                        status_code=401,
                    )
            return await call_next(request)
    app.include_router(router)
    return app


app = create_app()
