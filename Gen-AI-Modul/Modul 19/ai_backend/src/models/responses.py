# src/models/responses.py - 19.4 Pydantic response models
from typing import Optional

from pydantic import BaseModel


class ChatResponse(BaseModel):
    response: str
    session_id: Optional[str]
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int
    latency_ms: float


class IndexResponse(BaseModel):
    indexed: int
    collection: str
    total: int


class EmbedResponse(BaseModel):
    """19.10 Exercise 1."""
    model: str
    count: int
    dimensions: int
    embeddings: list[list[float]]


class SessionMessage(BaseModel):
    role: str
    content: str
    timestamp: float


class SessionHistoryResponse(BaseModel):
    """19.10 Exercise 2."""
    session_id: str
    message_count: int
    messages: list[SessionMessage]


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict
