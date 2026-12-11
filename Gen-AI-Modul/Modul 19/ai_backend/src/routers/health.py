# src/routers/health.py - 19.8 Health and metrics endpoints
import time

from fastapi import APIRouter, Request, Response

from src.config import settings
from src.middleware.metrics import render_metrics
from src.models.responses import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    uptime = round(time.time() - req.app.state.start_time, 1)

    # Run dependency checks
    checks: dict = {}

    # Check Anthropic reachability (chat & generate)
    try:
        await req.app.state.anthropic.models.list()
        checks["anthropic"] = "ok"
    except Exception as e:
        checks["anthropic"] = f"error: {e}"

    # Cek OpenRouter (embedding)
    try:
        await req.app.state.openai.models.list()
        checks["openrouter"] = "ok"
    except Exception as e:
        checks["openrouter"] = f"error: {e}"

    # Cek vector store
    try:
        req.app.state.retrieval.ping()
        checks["vector_store"] = "ok"
    except Exception as e:
        checks["vector_store"] = f"error: {e}"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=settings.app_version,
        checks=checks,
    )


@router.get("/metrics")
async def metrics() -> Response:
    """
    19.10 Exercise 3: metrik format Prometheus.
    Berisi http_requests_total, http_request_duration_seconds, llm_tokens_total.
    """
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)


@router.get("/metrics/summary")
async def metrics_summary(req: Request) -> dict:
    """
    19.8 Basic metrics endpoint (JSON, versi buku).
    Dipindah ke /metrics/summary karena /metrics sekarang format Prometheus.
    """
    state = req.app.state
    return {
        "uptime_seconds": round(time.time() - state.start_time, 1),
        "requests_total": state.requests_total,
        "requests_errored": state.requests_errored,
        "tokens_total": state.tokens_total,
    }
