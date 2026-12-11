# 20.8 Exercise 1: Tracing untuk RAG backend (Modul 19)
#
# Setiap request RAG menghasilkan SATU trace dengan span terpisah untuk:
#   embedding -> retrieval -> reranking -> generation
# Semua span dicatat sebagai JSON (satu baris per span) memakai JSONFormatter (20.2).
#
# Jalankan dari folder Gen-AI-Modul:
#   python "Modul 20/20.8.1_Traced_RAG_Backend.py"          # demo (klik ▶ juga bisa)
#   python "Modul 20/20.8.1_Traced_RAG_Backend.py" --serve  # server di http://localhost:8000/docs
#
# Sumber model:
#   - generation : Anthropic SDK lewat api.xkiro.com (qwen/qwen3.8-max:free)
#   - embedding  : embedding LOKAL berbasis hashing (gratis, tanpa API/internet).
#                  Di production ganti dengan model embedding sungguhan
#                  (mis. text-embedding-3-small) - cukup ubah fungsi embed_texts().
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

load_dotenv()

LLM_MODEL = "qwen/qwen3.8-max:free"
EMBED_DIM = 256


# ══════════════════════════════════════════════════════════════════════════════
# Structured JSON logging (dari 20.2)
# ══════════════════════════════════════════════════════════════════════════════
class JSONFormatter(logging.Formatter):
    SKIP = {
        "msg", "args", "levelname", "levelno", "pathname", "filename", "module",
        "exc_info", "exc_text", "stack_info", "lineno", "funcName", "created",
        "msecs", "relativeCreated", "thread", "threadName", "processName",
        "process", "name", "message", "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)
        for k, v in record.__dict__.items():
            if k not in self.SKIP:
                base[k] = v
        return json.dumps(base, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "httpx2", "anthropic", "chromadb", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


log = logging.getLogger("tracer")


# ══════════════════════════════════════════════════════════════════════════════
# Tracer (dari 20.3)
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    attributes: dict = field(default_factory=dict)
    status: str = "ok"

    @property
    def duration_ms(self) -> float:
        return 0.0 if self.end_time is None else round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "span_name": self.name,  # bukan "name": key itu dilarang di LogRecord
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
        }


class Tracer:
    def __init__(self, max_spans: int = 5000):
        self._spans: list[Span] = []
        self.max_spans = max_spans

    @contextmanager
    def span(self, name: str, trace_id: str, parent_id: Optional[str] = None, **attrs):
        span = Span(name=name, trace_id=trace_id, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield span
        except Exception as e:
            span.status = "error"
            span.set("error.message", str(e))
            raise
        finally:
            span.end_time = time.perf_counter()
            self._spans.append(span)
            self._spans = self._spans[-self.max_spans:]
            # Log span sebagai JSON (field span ikut di-merge oleh JSONFormatter)
            log.info("span completed", extra=span.to_dict())

    def get_trace(self, trace_id: str) -> list[Span]:
        return [s for s in self._spans if s.trace_id == trace_id]

    def print_trace(self, trace_id: str) -> None:
        spans = self.get_trace(trace_id)
        children: dict[Optional[str], list[Span]] = {}
        for s in spans:
            children.setdefault(s.parent_id, []).append(s)

        def walk(parent: Optional[str], depth: int) -> None:
            for s in sorted(children.get(parent, []), key=lambda x: x.start_time):
                mark = "✗" if s.status == "error" else "✓"
                attrs = ", ".join(f"{k}={v}" for k, v in s.attributes.items())
                print(f"  {'   ' * depth}{mark} {s.name:<12} {s.duration_ms:>9.1f} ms   {attrs}")
                walk(s.span_id, depth + 1)

        print(f"Trace {trace_id}:")
        walk(None, 0)


tracer = Tracer()


# ══════════════════════════════════════════════════════════════════════════════
# Komponen RAG
# ══════════════════════════════════════════════════════════════════════════════
def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embedding lokal sederhana (feature hashing kata + bigram, dinormalisasi).
    Cukup untuk demo tracing; ganti dengan model embedding sungguhan di production.
    """
    vectors = []
    for text in texts:
        toks = _tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        vec = [0.0] * EMBED_DIM
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            vec[h % EMBED_DIM] += 1.0 if (h >> 8) % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def rerank(query: str, candidates: list[dict], final_k: int) -> list[dict]:
    """
    Rerank ringan: gabungan skor vektor (70%) + overlap kata kunci (30%).
    (Bisa diganti LLM reranker seperti 15.6, tapi itu menambah 1 panggilan API.)
    """
    q = set(_tokens(query))
    for c in candidates:
        overlap = len(q & set(_tokens(c["text"]))) / max(len(q), 1)
        c["rerank_score"] = round(0.7 * c["vector_score"] + 0.3 * overlap, 4)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:final_k]


def generate(client: Anthropic, query: str, chunks: list[dict]) -> tuple[str, int, int]:
    context = "\n\n---\n\n".join(f"[Source: {c['source']}]\n{c['text']}" for c in chunks)
    # api.xkiro.com kadang MENGACAK teks pada mode non-stream (messages.create);
    # mode stream selalu rapi, jadi kita stream lalu gabungkan hasilnya.
    with client.messages.stream(
        model=LLM_MODEL,
        max_tokens=512,
        system="Answer the question using ONLY the provided context. "
               "If the context is insufficient, say so clearly. Do not hallucinate.",
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
    ) as stream:
        text = "".join(stream.text_stream)
        final = stream.get_final_message()
    return text, final.usage.input_tokens, final.usage.output_tokens


# ══════════════════════════════════════════════════════════════════════════════
# FastAPI app
# ══════════════════════════════════════════════════════════════════════════════
class Doc(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = "unknown"


class IndexRequest(BaseModel):
    documents: list[Doc] = Field(..., min_length=1)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)  # kandidat dari retrieval
    final_k: int = Field(default=2, ge=1, le=10)  # dipertahankan setelah rerank


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.collection = chromadb.EphemeralClient().get_or_create_collection(
        "ex1_traced_docs", metadata={"hnsw:space": "cosine"}
    )
    app.state.llm = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], base_url="https://api.xkiro.com")
    yield
    app.state.llm.close()


app = FastAPI(title="Traced RAG Backend (20.8 Ex 1)", lifespan=lifespan)


@app.post("/v1/rag/index")
def index_documents(body: IndexRequest, request: Request, response: Response) -> dict:
    tid = str(uuid.uuid4())[:8]
    col = request.app.state.collection
    with tracer.span("index_request", trace_id=tid, documents=len(body.documents)) as root:
        with tracer.span("embedding", trace_id=tid, parent_id=root.span_id) as sp:
            vectors = embed_texts([d.text for d in body.documents])
            sp.set("texts", len(vectors))
            sp.set("dims", EMBED_DIM)
        with tracer.span("store", trace_id=tid, parent_id=root.span_id) as sp:
            offset = col.count()
            col.add(
                ids=[f"doc_{offset + i}" for i in range(len(vectors))],
                documents=[d.text for d in body.documents],
                embeddings=vectors,
                metadatas=[{"source": d.source} for d in body.documents],
            )
            sp.set("total_docs", col.count())
    response.headers["X-Trace-ID"] = tid
    return {"indexed": len(vectors), "total": col.count(), "trace_id": tid}


@app.post("/v1/rag/query")
def rag_query(body: QueryRequest, request: Request, response: Response) -> dict:
    tid = str(uuid.uuid4())[:8]
    col = request.app.state.collection
    if col.count() == 0:
        raise HTTPException(status_code=404, detail="No documents indexed yet.")

    with tracer.span("rag_request", trace_id=tid, query=body.query[:80]) as root:
        # 1. Embedding
        with tracer.span("embedding", trace_id=tid, parent_id=root.span_id) as sp:
            q_vec = embed_texts([body.query])[0]
            sp.set("dims", len(q_vec))
            sp.set("model", f"local-hash-{EMBED_DIM}")

        # 2. Retrieval
        with tracer.span("retrieval", trace_id=tid, parent_id=root.span_id) as sp:
            res = col.query(
                query_embeddings=[q_vec],
                n_results=min(body.k, col.count()),
                include=["documents", "metadatas", "distances"],
            )
            candidates = [
                {"text": doc, "source": meta.get("source", "unknown"), "vector_score": round(1 - dist / 2, 4)}
                for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
            ]
            sp.set("candidates", len(candidates))
            sp.set("top_vector_score", candidates[0]["vector_score"] if candidates else 0)

        # 3. Reranking
        with tracer.span("reranking", trace_id=tid, parent_id=root.span_id) as sp:
            chunks = rerank(body.query, candidates, body.final_k)
            sp.set("kept", len(chunks))
            sp.set("top_rerank_score", chunks[0]["rerank_score"] if chunks else 0)

        # 4. Generation
        with tracer.span("generation", trace_id=tid, parent_id=root.span_id, model=LLM_MODEL) as sp:
            answer, input_tokens, output_tokens = generate(request.app.state.llm, body.query, chunks)
            sp.set("input_tokens", input_tokens)
            sp.set("output_tokens", output_tokens)
            sp.set("answer_chars", len(answer))

        root.set("chunks_used", len(chunks))

    response.headers["X-Trace-ID"] = tid
    return {
        "answer": answer,
        "sources": [{"source": c["source"], "rerank_score": c["rerank_score"]} for c in chunks],
        "trace_id": tid,
    }


@app.get("/traces/{trace_id}")
def get_trace(trace_id: str) -> dict:
    """Lihat semua span milik satu trace (urut sesuai waktu mulai)."""
    spans = sorted(tracer.get_trace(trace_id), key=lambda s: s.start_time)
    if not spans:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
    return {"trace_id": trace_id, "spans": [s.to_dict() for s in spans]}


# ══════════════════════════════════════════════════════════════════════════════
# Demo
# ══════════════════════════════════════════════════════════════════════════════
DEMO_DOCS = [
    {"text": "Reciprocal Rank Fusion scores documents as the sum of 1/(k + rank), with k = 60 by default.", "source": "rrf.md"},
    {"text": "Recommended chunk overlap is 10 to 20 percent of the chunk size.", "source": "chunking.md"},
    {"text": "HyDE embeds an LLM-generated hypothetical answer instead of the short user query.", "source": "hyde.md"},
    {"text": "Window memory keeps only the last N conversation turns.", "source": "memory.md"},
    {"text": "FastAPI streams LLM tokens to the client with Server-Sent Events.", "source": "api.md"},
]

if __name__ == "__main__":
    configure_logging()

    if "--serve" in sys.argv:
        import uvicorn

        print("Server: http://localhost:8000/docs  (Ctrl + C untuk berhenti)")
        uvicorn.run(app, host="127.0.0.1", port=8000, log_config=None)
        sys.exit(0)

    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        print("=== Log JSON setiap span (satu baris per span) ===")
        client.post("/v1/rag/index", json={"documents": DEMO_DOCS})
        r = client.post("/v1/rag/query", json={"query": "What is the default k in Reciprocal Rank Fusion?"})
        body = r.json()

        print(f"\n=== Hasil ===\nAnswer : {body['answer']}\nSources: {body['sources']}")
        print(f"Header X-Trace-ID: {r.headers['X-Trace-ID']}\n")
        tracer.print_trace(body["trace_id"])

        spans = client.get(f"/traces/{body['trace_id']}").json()["spans"]
        print(f"\nGET /traces/{body['trace_id']} -> {[s['span_name'] for s in spans]}")
