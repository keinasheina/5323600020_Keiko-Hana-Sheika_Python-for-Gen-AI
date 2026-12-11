# src/models/requests.py - 19.4 Pydantic request models
#
# FastAPI memvalidasi body request otomatis dengan model ini.
# Body yang tidak valid langsung dijawab 422 Unprocessable Entity.
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from src.config import ALLOWED_MODELS, settings

# Aturan nama koleksi ChromaDB: 3-512 karakter [a-zA-Z0-9._-],
# diawali & diakhiri huruf/angka. Divalidasi di sini supaya client dapat
# error 422 yang jelas, bukan 500 dari dalam ChromaDB.
COLLECTION_NAME = Field(
    default="default",
    min_length=3,
    max_length=512,
    pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*[a-zA-Z0-9]$",
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=100)
    model: str = Field(default=settings.default_model)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    system_prompt: Optional[str] = Field(default=None, max_length=10_000)
    stream: bool = False
    session_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        if v not in ALLOWED_MODELS:
            raise ValueError(f"Model must be one of {sorted(ALLOWED_MODELS)}")
        return v


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    collection_name: str = COLLECTION_NAME
    k: int = Field(default=5, ge=1, le=20)
    use_reranking: bool = False
    metadata_filter: Optional[dict] = None
    model: str = Field(default=settings.default_model)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        if v not in ALLOWED_MODELS:
            raise ValueError(f"Model must be one of {sorted(ALLOWED_MODELS)}")
        return v


class IndexDocument(BaseModel):
    text: str = Field(..., min_length=1)
    metadata: dict = Field(default_factory=dict)


class IndexRequest(BaseModel):
    """Di buku body /rag/index berupa dict bebas; di sini divalidasi dengan model."""
    collection_name: str = COLLECTION_NAME
    documents: list[IndexDocument] = Field(..., min_length=1, max_length=500)


class EmbedRequest(BaseModel):
    """19.10 Exercise 1: maksimal 100 teks per request, tiap teks tidak boleh kosong."""
    texts: list[Annotated[str, Field(min_length=1, max_length=8000)]] = Field(..., min_length=1, max_length=100)
    model: str = Field(default=settings.embed_model)
