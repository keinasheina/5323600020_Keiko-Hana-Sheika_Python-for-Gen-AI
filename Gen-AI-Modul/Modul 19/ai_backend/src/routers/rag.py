# src/routers/rag.py - 19.6 RAG endpoint
import time

from fastapi import APIRouter, Depends, HTTPException, Request

from src.middleware.metrics import record_tokens
from src.middleware.rate_limit import rate_limit_dep
from src.models.requests import IndexRequest, RAGRequest
from src.models.responses import IndexResponse, RAGResponse
from src.services.llm import chat_completion, embed

router = APIRouter()

RAG_SYSTEM_PROMPT = """Answer the question using ONLY the provided context.
If the context is insufficient, say so clearly. Do not hallucinate."""


@router.post("/rag/index", response_model=IndexResponse)
async def index_documents(
    body: IndexRequest,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> IndexResponse:
    """
    Index documents into a named collection.
    Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}
    """
    texts = [d.text for d in body.documents]
    metas = [d.metadata for d in body.documents]

    # Embed in batch
    embeddings = await embed(req.app.state.openai, texts)
    total = req.app.state.retrieval.add(body.collection_name, texts, embeddings, metas)

    return IndexResponse(indexed=len(texts), collection=body.collection_name, total=total)


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(
    request: RAGRequest,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> RAGResponse:
    start = time.perf_counter()
    retrieval = req.app.state.retrieval

    # 0. Pastikan koleksinya ada
    if retrieval.get_collection(request.collection_name) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )

    # 1. Embed query
    q_vector = (await embed(req.app.state.openai, [request.query]))[0]

    # 2. Retrieve from ChromaDB
    results = retrieval.query(request.collection_name, q_vector, request.k, request.metadata_filter)
    chunks, metas, dists = results["documents"], results["metadatas"], results["distances"]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    # 3. Build context
    context = "\n\n---\n\n".join(
        f"[Source: {m.get('source', 'unknown')}]\n{chunk}" for chunk, m in zip(chunks, metas)
    )

    # 4. Generate (Anthropic SDK)
    answer, input_tokens, output_tokens = await chat_completion(
        req.app.state.anthropic,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.query}"}],
        model=request.model,
        max_tokens=1024,
        system_prompt=RAG_SYSTEM_PROMPT,
    )
    req.app.state.tokens_total += input_tokens + output_tokens
    record_tokens(request.model, input_tokens, output_tokens)

    sources = [
        {"text": chunk[:100], "score": round(1 - dist / 2, 4), **meta}
        for chunk, dist, meta in zip(chunks, dists, metas)
    ]

    return RAGResponse(
        answer=answer,
        sources=sources,
        chunks_used=len(chunks),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )
