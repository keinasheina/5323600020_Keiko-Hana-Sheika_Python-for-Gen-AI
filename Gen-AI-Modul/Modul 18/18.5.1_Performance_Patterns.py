# 18.5 Performance Patterns (Streamlit, tanpa API key)
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 18/18.5.1_Performance_Patterns.py"
#
# @st.cache_resource : objek yang TIDAK bisa diserialisasi (API client, koneksi DB,
#                      model). Dibuat sekali per proses server, dipakai semua user.
# @st.cache_data     : data yang bisa diserialisasi (DataFrame, dict, list).
#                      Di-cache per kombinasi argumen, bisa diberi ttl.
import json
import time
from pathlib import Path

import chromadb
import streamlit as st

st.set_page_config(page_title="Performance Patterns", page_icon="⚡")
st.title("⚡ Performance Patterns")


@st.cache_resource
def get_vector_store(persist_dir: str = "/tmp/chroma_streamlit_demo"):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})


@st.cache_data(ttl=3600)  # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    time.sleep(2)  # simulasi file besar / lambat dibaca
    with open(filepath) as f:
        return json.load(f)


def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    """Progress indicator for long operations."""
    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()

    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name}...")
        time.sleep(0.5)  # ... indexing logic (embed + collection.add) ...
        progress.progress((i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}")

    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents.")


# ── Demo 1: cache_resource ───────────────────────────────────────────────────
st.subheader("1. @st.cache_resource")
collection = get_vector_store()
st.write(f"Objek koleksi ChromaDB: `{collection.name}` (id objek: `{id(collection)}`)")
st.caption("Klik tombol apa pun untuk memicu rerun: id objek tetap sama karena tidak dibuat ulang.")

# ── Demo 2: cache_data ───────────────────────────────────────────────────────
st.subheader("2. @st.cache_data")
demo_file = Path("/tmp/benchmark_results_demo.json")
if not demo_file.exists():
    demo_file.write_text(json.dumps([
        {"method": "Dense", "precision_at_3": 0.60},
        {"method": "BM25", "precision_at_3": 0.52},
        {"method": "Hybrid + RRF", "precision_at_3": 0.71},
    ]))

start = time.perf_counter()
results = load_benchmark_results(str(demo_file))
elapsed = time.perf_counter() - start
st.table(results)
st.caption(f"Waktu baca: {elapsed:.2f} detik (pertama ±2 detik, berikutnya ~0 detik karena cache)")

if st.button("Hapus cache data"):
    load_benchmark_results.clear()
    st.rerun()

# ── Demo 3: progress bar ─────────────────────────────────────────────────────
st.subheader("3. Progress indicator")
if st.button("Jalankan indexing (simulasi)"):
    index_with_progress(
        texts=["isi dokumen A", "isi dokumen B", "isi dokumen C", "isi dokumen D"],
        filenames=["a.txt", "b.txt", "c.txt", "d.txt"],
    )
