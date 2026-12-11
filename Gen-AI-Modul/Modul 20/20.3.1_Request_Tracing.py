# 20.3 Request Tracing (tanpa API key)
#
# Trace = catatan waktu end-to-end satu request yang dipecah menjadi beberapa
# span (langkah): rag_request -> retrieve -> generate. Dengan trace kita tahu
# langkah mana yang lambat atau gagal.
#
# Jalankan dari folder Gen-AI-Modul:
#   python "Modul 20/20.3.1_Request_Tracing.py"
import json
import logging
import random
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("tracer")


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    attributes: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    status: str = "ok"  # "ok" | "error"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def event(self, name: str, **attrs) -> None:
        self.events.append({"name": name, "ts": time.perf_counter(), **attrs})

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,  # tambahan: supaya pohon span bisa disusun ulang
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


class Tracer:
    def __init__(self):
        self._spans: list[Span] = []

    @contextmanager
    def span(self, name: str, trace_id: Optional[str] = None, parent_id: Optional[str] = None, **attrs):
        tid = trace_id or str(uuid.uuid4())[:8]
        span = Span(name=name, trace_id=tid, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield span
        except Exception as e:
            span.status = "error"
            span.set("error.message", str(e))
            raise
        finally:
            span.end_time = time.perf_counter()
            self._spans.append(span)
            log.info("Span completed", extra={"span": span.to_dict()})

    def get_trace(self, trace_id: str) -> list[Span]:
        return [s for s in self._spans if s.trace_id == trace_id]

    def print_trace(self, trace_id: str) -> None:
        """Tambahan: tampilkan trace sebagai pohon (seperti di Jaeger / LangSmith)."""
        spans = self.get_trace(trace_id)
        children: dict[Optional[str], list[Span]] = {}
        for s in spans:
            children.setdefault(s.parent_id, []).append(s)

        def walk(parent: Optional[str], depth: int) -> None:
            for s in sorted(children.get(parent, []), key=lambda x: x.start_time):
                mark = "✗" if s.status == "error" else "✓"
                attrs = ", ".join(f"{k}={v}" for k, v in s.attributes.items())
                print(f"  {'   ' * depth}{mark} {s.name:<12} {s.duration_ms:>8.1f} ms   {attrs}")
                walk(s.span_id, depth + 1)

        print(f"Trace {trace_id}:")
        walk(None, 0)


tracer = Tracer()  # module-level singleton


# Usage in a RAG request:
def traced_rag_query(question: str, retriever, generator) -> dict:
    tid = str(uuid.uuid4())[:8]
    with tracer.span("rag_request", trace_id=tid, question=question[:80]) as root:
        with tracer.span("retrieve", trace_id=tid, parent_id=root.span_id) as ret:
            chunks = retriever.retrieve(question, k=5)
            ret.set("chunks_returned", len(chunks))
            ret.set("top_score", chunks[0].score if chunks else 0)

        with tracer.span("generate", trace_id=tid, parent_id=root.span_id) as gen:
            answer = generator(question, chunks)
            gen.set("answer_chars", len(answer))

        root.set("total_chunks", len(chunks))
        return {"answer": answer, "trace_id": tid}


# ── Demo: retriever & generator tiruan (pakai sleep untuk mensimulasikan waktu) ──
@dataclass
class FakeChunk:
    text: str
    score: float


class FakeRetriever:
    def retrieve(self, question: str, k: int = 5) -> list[FakeChunk]:
        time.sleep(random.uniform(0.05, 0.12))  # seolah-olah query ke vector DB
        return [FakeChunk(f"chunk {i} about {question[:20]}", round(0.9 - i * 0.1, 2)) for i in range(k)]


def fake_generator(question: str, chunks: list[FakeChunk]) -> str:
    time.sleep(random.uniform(0.3, 0.6))  # seolah-olah memanggil LLM
    if "error" in question.lower():
        raise RuntimeError("LLM timeout")
    return f"Answer to '{question}' based on {len(chunks)} chunks."


if __name__ == "__main__":
    # Log span sebagai JSON satu baris (lihat 20.2)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)

    class JSONSpanFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            record.msg = json.dumps({"msg": record.msg, **record.span})
            return True

    log.addFilter(JSONSpanFilter())

    print("=== 1. Request sukses: log JSON per span ===")
    result = traced_rag_query("What is RAG?", FakeRetriever(), fake_generator)
    print(f"\nHasil: {result}\n")
    tracer.print_trace(result["trace_id"])

    print("\n=== 2. Request gagal di langkah generate ===")
    try:
        traced_rag_query("Trigger an error please", FakeRetriever(), fake_generator)
    except RuntimeError as e:
        print(f"\nError tertangkap: {e}\n")
    failed_tid = tracer._spans[-1].trace_id
    tracer.print_trace(failed_tid)
    print("\nDari trace terlihat: retrieve sukses, generate gagal -> masalahnya di LLM, bukan vector DB.")
