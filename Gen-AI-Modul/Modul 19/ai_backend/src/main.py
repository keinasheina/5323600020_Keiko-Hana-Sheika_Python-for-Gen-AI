# src/main.py - 19.3 Core application
#
# Jalankan dari folder "Modul 19/ai_backend":
#   uvicorn src.main:app --reload --port 8000
# Dokumentasi interaktif otomatis: http://localhost:8000/docs
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import settings
from src.middleware.logging import setup_logging
from src.middleware.metrics import observe_request
from src.routers import chat, embed, health, rag, sessions
from src.services.llm import create_anthropic_client, create_openai_client
from src.services.memory import SessionMemory
from src.services.retrieval import RetrievalService

setup_logging()
log = logging.getLogger("ai_backend")


# ── Lifespan: startup and shutdown ───────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialise shared resources (dibuat sekali, dipakai semua request)
    app.state.anthropic = create_anthropic_client()  # chat & generate
    app.state.openai = create_openai_client()        # embedding
    app.state.retrieval = RetrievalService()  # in-memory ChromaDB
    app.state.sessions = SessionMemory(settings.sessions_db)  # 19.10 Exercise 2
    app.state.start_time = time.time()
    app.state.requests_total = 0
    app.state.requests_errored = 0
    app.state.tokens_total = 0
    log.info("Application started")
    yield
    # Shutdown: close connections, flush buffers
    await app.state.anthropic.close()
    await app.state.openai.close()
    log.info("Application shut down cleanly")


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="GenAI Backend API",
    version=settings.app_version,
    description="Production API for LLM-powered features",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)


# ── Request timing + metrics middleware ──────────────────────────────────────
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    request.app.state.requests_total += 1  # dihitung untuk endpoint /metrics/summary
    try:
        response = await call_next(request)
    except Exception:
        # Exception diteruskan ke global_exception_handler -> 500
        request.app.state.requests_errored += 1
        observe_request(request, 500, start)
        raise
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)

    if response.status_code >= 500:
        request.app.state.requests_errored += 1
    # 19.10 Exercise 3: Prometheus http_requests_total & http_request_duration_seconds.
    # Catatan: untuk endpoint streaming, durasi diukur sampai header terkirim,
    # bukan sampai token terakhir.
    observe_request(request, response.status_code, start)
    log.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, elapsed)
    return response


# ── Global exception handler ─────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception on %s", request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ── Include routers ──────────────────────────────────────────────────────────
app.include_router(chat.router, prefix="/v1", tags=["chat"])
app.include_router(rag.router, prefix="/v1", tags=["rag"])
app.include_router(embed.router, prefix="/v1", tags=["embed"])        # 19.10 Exercise 1
app.include_router(sessions.router, prefix="/v1", tags=["sessions"])  # 19.10 Exercise 2
app.include_router(health.router, tags=["ops"])
