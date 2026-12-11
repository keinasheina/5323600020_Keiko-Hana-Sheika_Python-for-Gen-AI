# src/routers/chat.py - 19.5 Chat endpoint with streaming
#                       + 19.10 Exercise 2: session memory
#
# Jika request membawa session_id:
#   1. riwayat sesi diambil dari SessionMemory dan ditaruh SEBELUM pesan baru
#      (client cukup mengirim pesan terbarunya saja)
#   2. setelah model menjawab, pesan baru + jawaban disimpan ke riwayat
# Riwayat lengkap bisa dilihat di GET /v1/sessions/{session_id}.
import time
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import StreamingResponse

from src.config import settings
from src.middleware.logging import log_to_db
from src.middleware.metrics import record_tokens
from src.middleware.rate_limit import rate_limit_dep
from src.models.requests import ChatRequest
from src.models.responses import ChatResponse
from src.services.llm import chat_completion, stream_chat_response

router = APIRouter()


def _add_tokens(req: Request, model: str, input_tokens: int, output_tokens: int) -> None:
    req.app.state.tokens_total += input_tokens + output_tokens  # untuk /metrics/summary
    record_tokens(model, input_tokens, output_tokens)          # untuk /metrics (Prometheus)


def _build_messages(req: Request, request: ChatRequest) -> tuple[list[dict], list[dict]]:
    """Return (pesan untuk API = riwayat + pesan baru, pesan baru saja)."""
    new_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    if not request.session_id:
        return new_messages, new_messages

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in req.app.state.sessions.get_history(
            request.session_id, limit=settings.session_context_messages
        )
    ]
    # Percakapan harus diawali pesan user: buang pesan assistant di depan
    while history and history[0]["role"] != "user":
        history.pop(0)
    return history + new_messages, new_messages


def _save_session(req: Request, session_id: Optional[str], new_messages: list[dict], reply: str) -> None:
    if session_id and reply:
        req.app.state.sessions.append(session_id, new_messages + [{"role": "assistant", "content": reply}])


# ── Non-streaming endpoint ───────────────────────────────────────────────────
@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req: Request,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(rate_limit_dep),  # auth + rate limit
) -> ChatResponse:
    start = time.perf_counter()
    api_messages, new_messages = _build_messages(req, request)

    text, input_tokens, output_tokens = await chat_completion(
        req.app.state.anthropic,
        messages=api_messages,
        model=request.model,
        max_tokens=request.max_tokens,
        system_prompt=request.system_prompt,
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    _add_tokens(req, request.model, input_tokens, output_tokens)
    _save_session(req, request.session_id, new_messages, text)

    # 19.7: simpan log interaksi tanpa membuat user menunggu
    background_tasks.add_task(
        log_to_db,
        request.session_id or "anonymous",
        request.messages[-1].content,
        text,
        input_tokens + output_tokens,
        latency_ms,
    )

    return ChatResponse(
        response=text,
        session_id=request.session_id,
        model=request.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


# ── Streaming endpoint (Server-Sent Events) ──────────────────────────────────
@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> StreamingResponse:
    api_messages, new_messages = _build_messages(req, request)

    def on_done(input_tokens: int, output_tokens: int, full_text: str) -> None:
        _add_tokens(req, request.model, input_tokens, output_tokens)
        _save_session(req, request.session_id, new_messages, full_text)

    return StreamingResponse(
        stream_chat_response(
            client=req.app.state.anthropic,
            messages=api_messages,
            model=request.model,
            max_tokens=request.max_tokens,
            system_prompt=request.system_prompt,
            on_done=on_done,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )
