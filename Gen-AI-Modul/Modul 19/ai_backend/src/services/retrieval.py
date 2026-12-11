# src/services/retrieval.py - RAG retrieval service
#
# Di buku ChromaDB dibuat "lazy" di dalam endpoint /rag/index lewat
# hasattr(req.app.state, ...). Di sini dibungkus menjadi service yang
# dibuat sekali saat startup (lifespan) - lebih rapi dan mudah dites.
from typing import Optional

import chromadb


class RetrievalService:
    def __init__(self, persist_dir: Optional[str] = None):
        # persist_dir=None -> in-memory (hilang saat server restart)
        self._client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()

    def ping(self) -> None:
        """Health check: raise jika ChromaDB tidak merespons."""
        self._client.heartbeat()

    def get_collection(self, name: str):
        """Return koleksi yang sudah ada, atau None."""
        try:
            return self._client.get_collection(name)
        except Exception:
            return None

    def get_or_create_collection(self, name: str):
        return self._client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def add(self, name: str, texts: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> int:
        col = self.get_or_create_collection(name)
        offset = col.count()  # ID berurutan & unik (buku memakai hash() yang berubah tiap proses)
        col.add(
            ids=[f"{name}_{offset + i}" for i in range(len(texts))],
            documents=texts,
            embeddings=embeddings,
            # ChromaDB menolak metadata kosong {}, jadi beri nilai default
            metadatas=[m or {"source": "unknown"} for m in metadatas],
        )
        return col.count()

    def query(self, name: str, q_vector: list[float], k: int, where: Optional[dict] = None) -> dict:
        col = self.get_collection(name)
        if col is None or col.count() == 0:
            return {"documents": [], "metadatas": [], "distances": []}
        kwargs: dict = {
            "query_embeddings": [q_vector],
            "n_results": min(k, col.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if where:
            kwargs["where"] = where
        res = col.query(**kwargs)
        return {
            "documents": res["documents"][0],
            "metadatas": res["metadatas"][0],
            "distances": res["distances"][0],
        }
