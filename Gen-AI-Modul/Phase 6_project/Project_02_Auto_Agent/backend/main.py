# backend/main.py
import json, time, os, asyncio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, AsyncGenerator
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from backend.agent import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    extract_final_answer,
    extract_tool_calls,
    make_agent,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent, app.state.checkpointer = make_agent()
    app.state.start_time = time.time()
    yield


app = FastAPI(title="Autonomous Agent API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class QueryRequest(BaseModel):
    query:      str = Field(..., min_length=1, max_length=10_000)
    session_id: str = Field(default="default", max_length=128)
    model:      str = Field(default=DEFAULT_MODEL, min_length=1)


class QueryResponse(BaseModel):
    answer:     str
    tool_calls: list[dict]
    iterations: int
    session_id: str
    model:      str
    latency_ms: float


def describe_llm_error(e: Exception) -> str:
    """Ubah error dari OpenRouter menjadi pesan yang jelas untuk user."""
    status = getattr(e, "status_code", None)
    if status == 402:
        return "Saldo OpenRouter tidak cukup untuk model ini. Pilih model ':free' atau isi saldo OpenRouter."
    if status == 429:
        return ("Batas request OpenRouter tercapai (model gratis: 50 request/hari, reset 07:00 WIB). "
                "Tunggu sebentar atau coba lagi besok.")
    if status == 401:
        return "OPENROUTER_API_KEY tidak valid. Periksa file .env."
    if status in (400, 404):
        return f"Model tidak dikenal atau request ditolak OpenRouter: {e}"
    return f"{type(e).__name__}: {e}"


def _config(session_id: str, model: str) -> dict:
    # thread_id -> memori percakapan per sesi; model -> dipakai llm_node
    return {"configurable": {"thread_id": session_id, "model": model}}


@app.post("/agent/query", response_model=QueryResponse)
async def agent_query(req: QueryRequest):
    """Run the agent and return the complete response."""
    start = time.perf_counter()
    agent = app.state.agent
    config = _config(req.session_id, req.model)

    initial_state = {
        "messages":   [{"role": "user", "content": req.query}],
        "iteration":  0,
        "session_id": req.session_id,
    }

    try:
        # ainvoke: tidak memblokir server selama agent bekerja
        result = await agent.ainvoke(initial_state, config=config)
    except Exception as e:
        raise HTTPException(status_code=502, detail=describe_llm_error(e))

    return QueryResponse(
        answer     = extract_final_answer(result["messages"]),
        tool_calls = extract_tool_calls(result["messages"]),
        iterations = result["iteration"],
        session_id = req.session_id,
        model      = req.model,
        latency_ms = round((time.perf_counter() - start) * 1000, 2),
    )


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def run_agent_stream(query: str, session_id: str, model: str) -> AsyncGenerator[str, None]:
    """Run the agent and stream progress events as SSE."""
    agent = app.state.agent
    config = _config(session_id, model)

    # Stream each step event
    initial_state = {
        "messages":   [{"role": "user", "content": query}],
        "iteration":  0,
        "session_id": session_id,
    }

    try:
        # Use astream for async streaming of graph events
        async for event in agent.astream(initial_state, config=config, stream_mode="updates"):
            for node_name, node_output in event.items():
                if node_name == "llm":
                    # Check for tool calls in progress
                    messages = node_output.get("messages", [])
                    for msg in messages:
                        content = msg.get("content", [])
                        if isinstance(content, list):
                            for block in content:
                                if isinstance(block, dict) and block.get("type") == "tool_use":
                                    yield _sse({"type": "tool_call", "tool": block["name"], "input": block["input"]})
                                elif isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                                    yield _sse({"type": "thinking", "text": block["text"][:200]})

                elif node_name == "tools":
                    messages = node_output.get("messages", [])
                    for msg in messages:
                        for result_block in (msg.get("content") or []):
                            if isinstance(result_block, dict) and result_block.get("type") == "tool_result":
                                yield _sse({"type": "tool_result", "content": str(result_block.get("content", ""))[:300]})
    except Exception as e:
        # Kirim error sebagai event SSE agar frontend bisa menampilkannya
        yield _sse({"type": "error", "detail": describe_llm_error(e)})
        return

    # Final answer
    final_state = agent.get_state(config)
    answer = extract_final_answer(final_state.values.get("messages", []))
    yield _sse({"type": "done", "answer": answer})


@app.post("/agent/query/stream")
async def agent_stream(req: QueryRequest) -> StreamingResponse:
    """Stream agent progress events as Server-Sent Events."""
    return StreamingResponse(
        run_agent_stream(req.query, req.session_id, req.model),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/agent/models")
async def list_models() -> dict:
    """Daftar model yang disarankan (frontend memakai daftar ini)."""
    return {"default": DEFAULT_MODEL, "models": AVAILABLE_MODELS}


@app.get("/agent/sessions/{session_id}/notes")
async def get_session_notes(session_id: str) -> dict:
    """Return notes saved by the agent in this session."""
    from backend.tools import get_notes
    return {"session_id": session_id, "notes": get_notes(session_id)}


@app.get("/health")
async def health():
    return {"status": "ok", "uptime_s": round(time.time() - app.state.start_time, 1)}
