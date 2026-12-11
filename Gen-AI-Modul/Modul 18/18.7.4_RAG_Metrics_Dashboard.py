# 18.7 Exercise 4: RAG Chat dengan Live Metrics Dashboard
# Melacak jumlah pertanyaan, token yang dipakai, dan rata-rata latency
# retrieval per sesi, lalu menampilkannya di sidebar dengan st.metric.
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 18/18.7.4_RAG_Metrics_Dashboard.py"
import os
import time

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_MODEL = "openai/gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"

SAMPLE_DOC = """RAG has three stages: offline indexing, online retrieval and online generation.
Chunk overlap of 10-20 percent keeps context that spans chunk boundaries.
HyDE embeds an LLM-generated hypothetical answer instead of the short query.
Reciprocal Rank Fusion scores documents as the sum of 1/(k + rank), with k = 60 by default.
Hybrid search blends BM25 keyword scores and dense cosine similarity using a weight alpha.
Window memory keeps the last N turns; summary memory compresses older turns into a summary.
SQLite is enough for single-server deployments; move to PostgreSQL for multi-process writes."""

st.set_page_config(page_title="RAG Metrics", page_icon="📊", layout="wide")
st.title("📊 RAG Chat with Live Metrics")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={"HTTP-Referer": "https://github.com/", "X-Title": "Python For GenAI"},
    )


@st.cache_resource
def get_vector_store():
    return chromadb.EphemeralClient().get_or_create_collection(
        "metrics_docs", metadata={"hnsw:space": "cosine"}
    )


client = get_client()
collection = get_vector_store()

# ── Session state ────────────────────────────────────────────────────────────
defaults = {
    "messages": [],
    "indexed_files": [],
    "metrics": {
        "queries": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "embedding_calls": 0,
        "retrieval_latencies": [],   # detik, per query
        "generation_latencies": [],  # detik, per query
    },
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value
metrics = st.session_state.metrics


# ── Helpers ──────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = 300, overlap: int = 40) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += size - overlap
    return [c for c in chunks if c.strip()]


def embed(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    metrics["embedding_calls"] += 1
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def index_document(text: str, name: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    offset = collection.count()
    collection.add(
        ids=[f"{name}_{offset + i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embed(chunks),
        metadatas=[{"filename": name} for _ in chunks],
    )
    st.session_state.indexed_files.append(name)
    return len(chunks)


def retrieve(query: str, k: int) -> tuple[list[str], float]:
    """Return (chunks, latency_detik)."""
    start = time.perf_counter()
    if collection.count() == 0:
        return [], 0.0
    res = collection.query(
        query_embeddings=[embed([query])[0]],
        n_results=min(k, collection.count()),
        include=["documents"],
    )
    return res["documents"][0], time.perf_counter() - start


def stream_with_usage(stream, usage_holder: dict):
    """Teruskan teks ke st.write_stream sambil menangkap usage di chunk terakhir."""
    for chunk in stream:
        if getattr(chunk, "usage", None):
            usage_holder["usage"] = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def render_metrics() -> None:
    lat = metrics["retrieval_latencies"]
    gen = metrics["generation_latencies"]
    total_tokens = metrics["prompt_tokens"] + metrics["completion_tokens"]
    with metrics_box.container():
        st.subheader("📈 Session metrics")
        c1, c2 = st.columns(2)
        c1.metric("Queries", metrics["queries"])
        c2.metric("Total tokens", f"{total_tokens:,}")
        c1.metric("Prompt tokens", f"{metrics['prompt_tokens']:,}")
        c2.metric("Output tokens", f"{metrics['completion_tokens']:,}")
        c1.metric(
            "Avg retrieval",
            f"{sum(lat) / len(lat) * 1000:.0f} ms" if lat else "-",
            delta=f"{(lat[-1] - sum(lat) / len(lat)) * 1000:+.0f} ms (last)" if len(lat) > 1 else None,
            delta_color="inverse",
        )
        c2.metric("Avg generation", f"{sum(gen) / len(gen):.2f} s" if gen else "-")
        st.caption(f"Embedding API calls: {metrics['embedding_calls']}")


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload .txt or .md", type=["txt", "md"], accept_multiple_files=True)
    for file in uploaded or []:
        if file.name not in st.session_state.indexed_files:
            with st.spinner(f"Indexing {file.name}..."):
                n = index_document(file.read().decode("utf-8", errors="ignore"), file.name)
            st.success(f"{file.name}: {n} chunks")
    if "sample.txt" not in st.session_state.indexed_files and st.button("Load sample document"):
        index_document(SAMPLE_DOC, "sample.txt")
        st.rerun()
    for name in st.session_state.indexed_files:
        st.caption(f"✓ {name}")
    k = st.slider("Chunks to retrieve", 1, 8, 3)
    st.divider()
    metrics_box = st.empty()  # diisi ulang setelah setiap query (live)

render_metrics()

# ── Chat ─────────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask about your documents..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    chunks, retrieval_latency = retrieve(user_input, k)
    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    system = f"""Answer the user's question using ONLY the context below.
If the context does not contain the answer, say so clearly.

Context:
{context}"""

    with st.chat_message("assistant"):
        usage_holder: dict = {}
        gen_start = time.perf_counter()
        try:
            stream = client.chat.completions.create(
                model=LLM_MODEL,
                max_tokens=800,
                stream=True,
                stream_options={"include_usage": True},  # minta jumlah token di chunk terakhir
                messages=[{"role": "system", "content": system}] + st.session_state.messages,
            )
            reply = st.write_stream(stream_with_usage(stream, usage_holder))
        except Exception as e:
            reply = f"⚠️ Error dari API: {e}"
            st.error(reply)
        gen_latency = time.perf_counter() - gen_start
        st.caption(f"Retrieval {retrieval_latency * 1000:.0f} ms · generation {gen_latency:.2f} s · {len(chunks)} chunks")

    st.session_state.messages.append({"role": "assistant", "content": reply})

    # Update metrics
    metrics["queries"] += 1
    metrics["retrieval_latencies"].append(retrieval_latency)
    metrics["generation_latencies"].append(gen_latency)
    usage = usage_holder.get("usage")
    if usage:
        metrics["prompt_tokens"] += usage.prompt_tokens or 0
        metrics["completion_tokens"] += usage.completion_tokens or 0
    else:
        # Fallback: estimasi kasar 4 karakter ≈ 1 token
        metrics["prompt_tokens"] += (len(system) + sum(len(m["content"]) for m in st.session_state.messages)) // 4
        metrics["completion_tokens"] += len(reply) // 4

    render_metrics()  # perbarui dashboard di sidebar tanpa menunggu rerun
