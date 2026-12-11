# tests/test_chat.py - 19.9 Running and Testing
# Jalankan dari folder "Modul 19/ai_backend":  pytest -v
import json

from src.middleware.logging import read_logs
from src.middleware.rate_limit import rate_limiter
from tests.conftest import API_HEADERS

HI = {"messages": [{"role": "user", "content": "hi"}]}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")
    assert "X-Process-Time-Ms" in response.headers


def test_chat_missing_auth(client):
    response = client.post("/v1/chat", json=HI)
    # Buku: 403. Sejak FastAPI 0.11x header yang hilang dijawab 401 Unauthorized.
    assert response.status_code == 401


def test_chat_wrong_api_key(client):
    response = client.post("/v1/chat", headers={"X-API-Key": "salah"}, json=HI)
    assert response.status_code == 401


def test_chat_invalid_model(client):
    response = client.post(
        "/v1/chat",
        headers=API_HEADERS,
        json={**HI, "model": "gpt-9000"},
    )
    assert response.status_code == 422  # pydantic validation error


def test_chat_invalid_role(client):
    response = client.post(
        "/v1/chat",
        headers=API_HEADERS,
        json={"messages": [{"role": "robot", "content": "hi"}]},
    )
    assert response.status_code == 422


def test_chat_success_and_background_log(client):
    response = client.post(
        "/v1/chat",
        headers=API_HEADERS,
        json={**HI, "session_id": "test-session-1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "Echo: hi"
    assert body["input_tokens"] == 12 and body["output_tokens"] == 5
    assert body["session_id"] == "test-session-1"

    # Background task sudah menulis ke SQLite setelah response dikirim
    logs = read_logs(limit=1)
    assert logs[0]["session_id"] == "test-session-1"
    assert logs[0]["tokens"] == 17


def test_chat_stream_sse_format(client):
    with client.stream("POST", "/v1/chat/stream", headers=API_HEADERS, json=HI) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        raw = "".join(response.iter_text())

    events = [json.loads(block[len("data: "):]) for block in raw.strip().split("\n\n")]
    tokens = [e["content"] for e in events if e["type"] == "token"]
    assert "".join(tokens) == "Hello from the stream"
    assert events[-1] == {"type": "done", "input_tokens": 10, "output_tokens": 4}


def test_rate_limit(client):
    rate_limiter.rpm = 2  # batasi sementara: 2 request / menit
    try:
        assert client.post("/v1/chat", headers=API_HEADERS, json=HI).status_code == 200
        assert client.post("/v1/chat", headers=API_HEADERS, json=HI).status_code == 200
        third = client.post("/v1/chat", headers=API_HEADERS, json=HI)
        assert third.status_code == 429
        assert "Retry-After" in third.headers
    finally:
        rate_limiter.rpm = 60


def test_metrics_counts_tokens(client):
    client.post("/v1/chat", headers=API_HEADERS, json=HI)
    metrics = client.get("/metrics/summary").json()
    assert metrics["requests_total"] >= 1
    assert metrics["tokens_total"] >= 17
