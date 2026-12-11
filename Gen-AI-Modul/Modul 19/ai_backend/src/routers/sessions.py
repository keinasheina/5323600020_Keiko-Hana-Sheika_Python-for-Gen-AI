# src/routers/sessions.py - 19.10 Exercise 2: GET /v1/sessions/{session_id}
from fastapi import APIRouter, Depends, HTTPException, Request

from src.middleware.rate_limit import rate_limit_dep
from src.models.responses import SessionHistoryResponse

router = APIRouter()


@router.get("/sessions/{session_id}", response_model=SessionHistoryResponse)
async def get_session(
    session_id: str,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> SessionHistoryResponse:
    """Ambil seluruh riwayat pesan sebuah sesi."""
    messages = req.app.state.sessions.get_history(session_id)
    if not messages:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return SessionHistoryResponse(session_id=session_id, message_count=len(messages), messages=messages)


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> dict:
    """Hapus seluruh riwayat sebuah sesi."""
    deleted = req.app.state.sessions.delete(session_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"session_id": session_id, "deleted_messages": deleted}
