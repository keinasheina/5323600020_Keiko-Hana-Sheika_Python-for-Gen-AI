# src/routers/embed.py - 19.10 Exercise 1: POST /v1/embed
#
# Menerima daftar teks, mengembalikan embedding sebagai list array float.
# Validasi (lewat EmbedRequest): minimal 1, maksimal 100 teks, tiap teks tidak kosong.
# Lebih dari 100 teks -> 422 Unprocessable Entity.
from fastapi import APIRouter, Depends, Request

from src.middleware.rate_limit import rate_limit_dep
from src.models.requests import EmbedRequest
from src.models.responses import EmbedResponse
from src.services.llm import embed

router = APIRouter()


@router.post("/embed", response_model=EmbedResponse)
async def create_embeddings(
    request: EmbedRequest,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> EmbedResponse:
    vectors = await embed(req.app.state.openai, request.texts, model=request.model)
    return EmbedResponse(
        model=request.model,
        count=len(vectors),
        dimensions=len(vectors[0]) if vectors else 0,
        embeddings=vectors,
    )
