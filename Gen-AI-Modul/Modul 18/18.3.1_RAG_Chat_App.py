# 18.3 RAG Chat App with File Upload (Streamlit)
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 18/18.3.1_RAG_Chat_App.py"
#
# Alur: upload .txt/.md -> dipotong (chunk) -> di-embed -> disimpan di ChromaDB
#       -> setiap pertanyaan mengambil chunk relevan -> LLM menjawab dari konteks.
import os

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_MODEL = "openai/gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title("📚 Chat with Your Documents")


# ── Clients ──────────────────────────────────────────────────────────────────
# Di buku: Anthropic untuk generate + OpenAI untuk embedding.
# Di sini keduanya lewat OpenRouter dengan satu client.
@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )


@st.cache_resource
def get_vector_store():
    client = chromadb.EphemeralClient()  # in-memory, hilang saat server berhenti
    return client.get_or_create_collection("uploaded_docs", metadata={"hnsw:space": "cosine"})


client = get_client()
collection = get_vector_store()

# ── Session state ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0


# ── Helpers ──────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += size - overlap
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), 100):  # batch 100 agar aman untuk file besar
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i: i + 100])
        all_embeddings.extend(e.embedding for e in sorted(resp.data, key=lambda x: x.index))
    return all_embeddings


def index_document(text: str, filename: str) -> int:
    chunks = [c for c in chunk_text(text) if c.strip()]
    if not chunks:
        return 0
    embeddings = embed(chunks)
    # Pakai jumlah dokumen di koleksi agar ID tetap unik walau session baru
    doc_id = f"doc_{st.session_state.doc_counter}_{collection.count()}"
    st.session_state.doc_counter += 1
    collection.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[tuple[str, str]]:
    """Return list of (filename, chunk_text)."""
    if collection.count() == 0:
        return []
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas"],
    )
    return [
        (meta.get("filename", "?"), doc)
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


# ── Sidebar: file upload ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload Documents")
    uploaded = st.file_uploader(
        "Upload .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    n = index_document(text, file.name)
                    st.session_state.indexed_files.append(file.name)
                    st.success(f"{file.name}: {n} chunks indexed")

    if st.session_state.indexed_files:
        st.subheader("Indexed files")
        for f in st.session_state.indexed_files:
            st.caption(f"✓ {f}")

    st.divider()
    k = st.slider("Chunks to retrieve", 1, 8, 4)
    show_src = st.checkbox("Show retrieved context", value=False)

    if st.button("Clear all"):
        st.session_state.messages = []
        st.session_state.indexed_files = []
        # Kosongkan juga vector store-nya
        existing = collection.get()
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
        st.rerun()

# ── Main chat ────────────────────────────────────────────────────────────────
if show_src:
    col_chat, col_context = st.columns([3, 1])
else:
    col_chat, col_context = st.container(), None

with col_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# st.chat_input diletakkan di luar kolom supaya selalu menempel di bawah layar
user_input = st.chat_input("Ask about your documents...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with col_chat:
        with st.chat_message("user"):
            st.markdown(user_input)

    # Retrieve context
    hits = retrieve(user_input, k=k)
    context = (
        "\n\n---\n\n".join(f"[{fname}]\n{chunk}" for fname, chunk in hits)
        if hits else "No documents indexed yet."
    )

    if col_context is not None:
        with col_context:
            st.subheader("Retrieved context")
            for i, (fname, chunk) in enumerate(hits, 1):
                with st.expander(f"Chunk {i} · {fname}"):
                    st.caption(chunk[:300])

    system = f"""Answer the user's question using ONLY the context below.
If the context does not contain the answer, say so clearly.

Context:
{context}"""

    with col_chat:
        with st.chat_message("assistant"):
            try:
                stream = client.chat.completions.create(
                    model=LLM_MODEL,
                    max_tokens=1024,
                    stream=True,
                    messages=[{"role": "system", "content": system}] + st.session_state.messages,
                )
                reply = st.write_stream(stream)
            except Exception as e:
                reply = f"⚠️ Error dari API: {e}"
                st.error(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
