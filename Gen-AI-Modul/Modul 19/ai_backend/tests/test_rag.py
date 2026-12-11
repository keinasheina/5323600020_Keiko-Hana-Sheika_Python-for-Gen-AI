# tests/test_rag.py - test endpoint /v1/rag/index dan /v1/rag/query
from tests.conftest import API_HEADERS

DOCS = {
    "collection_name": "test_docs",
    "documents": [
        {"text": "RAG retrieves documents before generation.", "metadata": {"source": "rag.md"}},
        {"text": "FastAPI supports streaming with Server-Sent Events.", "metadata": {"source": "api.md"}},
        {"text": "Window memory keeps the last N turns.", "metadata": {"source": "memory.md"}},
    ],
}


def test_rag_query_unknown_collection(client):
    response = client.post(
        "/v1/rag/query",
        headers=API_HEADERS,
        json={"query": "anything", "collection_name": "does_not_exist"},
    )
    assert response.status_code == 404


def test_rag_index_requires_documents(client):
    response = client.post(
        "/v1/rag/index",
        headers=API_HEADERS,
        json={"collection_name": "x", "documents": []},
    )
    assert response.status_code == 422


def test_rag_invalid_collection_name(client):
    # Nama terlalu pendek / diawali underscore ditolak ChromaDB -> harus 422, bukan 500
    for bad in ["kb", "_private", "has space"]:
        response = client.post(
            "/v1/rag/index",
            headers=API_HEADERS,
            json={"collection_name": bad, "documents": [{"text": "x"}]},
        )
        assert response.status_code == 422, bad


def test_health_all_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok", body["checks"]


def test_rag_index_and_query(client):
    index = client.post("/v1/rag/index", headers=API_HEADERS, json=DOCS)
    assert index.status_code == 200
    assert index.json()["indexed"] == 3

    response = client.post(
        "/v1/rag/query",
        headers=API_HEADERS,
        json={"query": "How does FastAPI stream tokens?", "collection_name": "test_docs", "k": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["chunks_used"] == 2
    # Dokumen tentang FastAPI harus berada di peringkat pertama
    assert body["sources"][0]["source"] == "api.md"
    assert body["answer"].startswith("Echo:")


def test_rag_metadata_filter(client):
    client.post("/v1/rag/index", headers=API_HEADERS, json={**DOCS, "collection_name": "filter_docs"})
    response = client.post(
        "/v1/rag/query",
        headers=API_HEADERS,
        json={
            "query": "streaming",
            "collection_name": "filter_docs",
            "metadata_filter": {"source": {"$eq": "memory.md"}},
        },
    )
    assert response.status_code == 200
    assert {s["source"] for s in response.json()["sources"]} == {"memory.md"}
