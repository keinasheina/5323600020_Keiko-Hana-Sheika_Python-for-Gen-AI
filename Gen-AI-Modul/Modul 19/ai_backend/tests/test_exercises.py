# tests/test_exercises.py - test untuk 19.10 Exercise 1, 2, 3
from tests.conftest import API_HEADERS

# ══════════════════════════════════════════════════════════════════════════════
# Exercise 1: POST /v1/embed
# ══════════════════════════════════════════════════════════════════════════════


def test_embed_returns_float_arrays(client):
    response = client.post("/v1/embed", headers=API_HEADERS, json={"texts": ["RAG with FastAPI", "vector memory"]})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["dimensions"] == 8  # embedding tiruan di conftest = 8 dimensi
    assert all(isinstance(x, float) for vec in body["embeddings"] for x in vec)


def test_embed_accepts_exactly_100(client):
    response = client.post("/v1/embed", headers=API_HEADERS, json={"texts": [f"text {i}" for i in range(100)]})
    assert response.status_code == 200
    assert response.json()["count"] == 100


def test_embed_rejects_more_than_100(client):
    response = client.post("/v1/embed", headers=API_HEADERS, json={"texts": [f"text {i}" for i in range(101)]})
    assert response.status_code == 422


def test_embed_rejects_empty(client):
    assert client.post("/v1/embed", headers=API_HEADERS, json={"texts": []}).status_code == 422
    assert client.post("/v1/embed", headers=API_HEADERS, json={"texts": ["ok", ""]}).status_code == 422


def test_embed_requires_auth(client):
    assert client.post("/v1/embed", json={"texts": ["hi"]}).status_code == 401


# ══════════════════════════════════════════════════════════════════════════════
# Exercise 2: session memory + GET /v1/sessions/{session_id}
# ══════════════════════════════════════════════════════════════════════════════


def _chat(client, session_id: str, text: str):
    return client.post(
        "/v1/chat",
        headers=API_HEADERS,
        json={"messages": [{"role": "user", "content": text}], "session_id": session_id},
    )


def test_session_history_is_saved(client):
    _chat(client, "sess-a", "Hi, my name is Keiko")
    _chat(client, "sess-a", "What is my name?")

    response = client.get("/v1/sessions/sess-a", headers=API_HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["message_count"] == 4  # 2 x (user + assistant)
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user", "assistant"]
    assert body["messages"][0]["content"] == "Hi, my name is Keiko"


def test_session_history_is_sent_to_model(client, monkeypatch):
    """Pesan kedua harus dikirim ke model BERSAMA riwayat pesan pertama."""
    _chat(client, "sess-b", "Remember the number 42")

    sent = {}
    original = client.app.state.anthropic.messages.create

    async def spy_create(**kwargs):
        sent["messages"] = kwargs["messages"]
        return await original(**kwargs)

    monkeypatch.setattr(client.app.state.anthropic.messages, "create", spy_create)
    _chat(client, "sess-b", "What number?")

    contents = [m["content"] for m in sent["messages"]]
    assert contents[0] == "Remember the number 42"
    assert contents[-1] == "What number?"
    assert len(contents) == 3  # user, assistant (riwayat) + user (baru)


def test_sessions_are_isolated(client):
    _chat(client, "sess-c", "Only in C")
    _chat(client, "sess-d", "Only in D")
    c = client.get("/v1/sessions/sess-c", headers=API_HEADERS).json()
    assert all("D" not in m["content"] for m in c["messages"])


def test_stream_also_saves_session(client):
    with client.stream(
        "POST",
        "/v1/chat/stream",
        headers=API_HEADERS,
        json={"messages": [{"role": "user", "content": "stream me"}], "session_id": "sess-stream"},
    ) as response:
        "".join(response.iter_text())

    body = client.get("/v1/sessions/sess-stream", headers=API_HEADERS).json()
    assert body["messages"][-1] == {**body["messages"][-1], "role": "assistant", "content": "Hello from the stream"}


def test_session_not_found_and_delete(client):
    assert client.get("/v1/sessions/does-not-exist", headers=API_HEADERS).status_code == 404

    _chat(client, "sess-del", "to be deleted")
    deleted = client.delete("/v1/sessions/sess-del", headers=API_HEADERS)
    assert deleted.status_code == 200 and deleted.json()["deleted_messages"] == 2
    assert client.get("/v1/sessions/sess-del", headers=API_HEADERS).status_code == 404


def test_session_requires_auth(client):
    assert client.get("/v1/sessions/sess-a").status_code == 401


# ══════════════════════════════════════════════════════════════════════════════
# Exercise 3: Prometheus metrics di /metrics
# ══════════════════════════════════════════════════════════════════════════════


def _metric_value(text: str, prefix: str) -> float:
    """Jumlahkan semua baris metrik yang diawali `prefix` (mengabaikan komentar #)."""
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith(prefix) and not line.startswith("#")
    )


def test_prometheus_format_and_metric_names(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    text = response.text
    assert "# TYPE http_requests_total counter" in text
    assert "# TYPE http_request_duration_seconds histogram" in text
    assert "# TYPE llm_tokens_total counter" in text


def test_prometheus_counts_requests_and_tokens(client):
    before = client.get("/metrics").text
    _chat(client, "sess-metrics", "count my tokens")
    after = client.get("/metrics").text

    chat_prefix = 'http_requests_total{method="POST",path="/v1/chat",status="200"}'
    assert _metric_value(after, chat_prefix) == _metric_value(before, chat_prefix) + 1

    model_input = 'llm_tokens_total{model="qwen/qwen3.8-max:free",type="input"}'
    model_output = 'llm_tokens_total{model="qwen/qwen3.8-max:free",type="output"}'
    assert _metric_value(after, model_input) - _metric_value(before, model_input) == 12
    assert _metric_value(after, model_output) - _metric_value(before, model_output) == 5

    # Histogram punya _count, _sum, dan _bucket
    assert 'http_request_duration_seconds_count{method="POST",path="/v1/chat"}' in after


def test_prometheus_uses_route_template_not_raw_url(client):
    """session_id di URL tidak boleh jadi label baru (high cardinality)."""
    client.get("/v1/sessions/abc-123", headers=API_HEADERS)
    text = client.get("/metrics").text
    assert 'path="/v1/sessions/{session_id}"' in text
    assert "abc-123" not in text
