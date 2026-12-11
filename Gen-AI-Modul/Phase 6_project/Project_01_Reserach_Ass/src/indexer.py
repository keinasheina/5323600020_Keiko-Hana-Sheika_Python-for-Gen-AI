# src/indexer.py
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from src.ingestion import DocumentChunk, ingest_file

load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent.parent
# Simpan database di folder proyek, apa pun folder tempat "streamlit run" dijalankan
CHROMA_DIR = str(PROJECT_DIR / "data" / "chroma_db")

# ── Pilihan embedding (atur lewat .env: EMBED_PROVIDER=local / openrouter) ────
#   local      : model all-MiniLM-L6-v2 bawaan ChromaDB, gratis, jalan di laptop.
#                Diunduh otomatis SEKALI (±80 MB) saat pertama dipakai.
#   openrouter : openai/text-embedding-3-small lewat OpenRouter (butuh saldo).
EMBED_PROVIDER = os.environ.get("EMBED_PROVIDER", "local").lower()
OPENROUTER_EMBED_MODEL = "openai/text-embedding-3-small"


def get_openrouter_client() -> OpenAI:
    # Inisialisasi OpenAI client menggunakan OpenRouter
    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )


class Embedder:
    """Satu tempat untuk membuat embedding, dipakai indexer DAN retriever
    (embedding dokumen dan pertanyaan wajib memakai model yang sama)."""

    def __init__(self, provider: str = EMBED_PROVIDER):
        if provider not in ("local", "openrouter"):
            raise ValueError("EMBED_PROVIDER harus 'local' atau 'openrouter'")
        self.provider = provider
        if provider == "openrouter":
            self._client = get_openrouter_client()
            self.model_name = OPENROUTER_EMBED_MODEL
        else:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._local = DefaultEmbeddingFunction()
            self.model_name = "all-MiniLM-L6-v2 (local)"

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed in batches of 100."""
        if self.provider == "local":
            return [list(map(float, v)) for v in self._local(texts)]
        embeddings: list[list[float]] = []
        for i in range(0, len(texts), 100):
            batch = texts[i : i + 100]
            resp = self._client.embeddings.create(model=OPENROUTER_EMBED_MODEL, input=batch)
            embeddings.extend(e.embedding for e in sorted(resp.data, key=lambda x: x.index))
        return embeddings


class ResearchIndex:
    """Manages a persistent ChromaDB collection for the research assistant."""

    def __init__(self, persist_dir: str = CHROMA_DIR, provider: str = EMBED_PROVIDER):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.embedder = Embedder(provider)
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        # Koleksi terpisah per provider: vektor dari model berbeda tidak boleh dicampur
        # (ukuran dan "ruang" vektornya berbeda).
        self._collection = self._chroma.get_or_create_collection(
            name=f"research_docs_{self.embedder.provider}",
            metadata={"hnsw:space": "cosine"},
        )

    def indexed_sources(self) -> list[str]:
        """Return list of unique source filenames in the index."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        return sorted({m["source"] for m in results["metadatas"]})

    def is_indexed(self, filename: str) -> bool:
        return filename in self.indexed_sources()

    def add_file(self, path: str, chunk_size: int = 800, overlap: int = 100) -> int:
        """Ingest, embed, and index a file. Returns number of chunks added."""
        chunks = ingest_file(path, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return 0

        # Skip chunks already in the index
        existing_ids = set(self._collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.doc_id not in existing_ids]
        if not new_chunks:
            return 0

        texts = [c.text for c in new_chunks]
        embeddings = self.embedder.embed(texts)
        ids = [c.doc_id for c in new_chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page or 0,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(new_chunks)

    def remove_file(self, filename: str) -> int:
        """Remove all chunks for a given source file."""
        results = self._collection.get(
            where={"source": {"$eq": filename}},
            include=[],
        )
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
        return len(results["ids"])

    @property
    def collection(self):
        return self._collection

    @property
    def total_chunks(self) -> int:
        return self._collection.count()
