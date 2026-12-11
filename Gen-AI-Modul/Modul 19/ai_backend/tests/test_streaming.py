# tests/test_streaming.py - 19.10 Exercise 4: test streaming endpoint
#
# Memverifikasi bahwa:
#   (a) setiap chunk adalah format SSE yang valid
#   (b) event "done" datang di akhir
#   (c) total token di event "done" bernilai positif
#
# Ada dua versi:
#   - test_stream_*_mocked : memakai mock (cepat, gratis, selalu jalan)
#   - test_stream_live     : memanggil API sungguhan, hanya jalan jika
#                            RUN_LIVE_TESTS=1 pytest tests/test_streaming.py -v
import json

from tests.conftest import API_HEADERS

VALID_TYPES = {"token", "done", "error"}
BODY = {"messages": [{"role": "user", "content": "Count from 1 to 5."}], "max_tokens": 100}


def parse_sse_event(block: str) -> dict:
    """
    Validasi SATU event SSE dan kembalikan isinya.
    Format yang benar:  data: {json}   (satu baris, diakhiri baris kosong)
    """
    assert block.startswith("data: "), f"Event harus diawali 'data: ': {block!r}"
    assert "\n" not in block, f"Event harus satu baris: {block!r}"
    event = json.loads(block[len("data: "):])  # gagal jika bukan JSON valid
    assert event.get("type") in VALID_TYPES, f"type tidak dikenal: {event}"
    if event["type"] == "token":
        assert isinstance(event["content"], str)
    return event


def parse_sse_stream(raw: str) -> list[dict]:
    """Pecah seluruh stream menjadi event, sambil memvalidasi setiap event."""
    assert raw.endswith("\n\n"), "Stream SSE harus diakhiri baris kosong"
    return [parse_sse_event(block) for block in raw[:-2].split("\n\n")]


def collect_stream(client) -> tuple[list[str], str]:
    """Return (daftar chunk mentah yang diterima, gabungan semua chunk)."""
    with client.stream("POST", "/v1/chat/stream", headers=API_HEADERS, json=BODY) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        chunks = [c for c in response.iter_text() if c]
    return chunks, "".join(chunks)


def assert_stream_contract(events: list[dict]) -> None:
    # (b) event done ada tepat satu kali dan berada di paling akhir
    types = [e["type"] for e in events]
    assert "error" not in types, f"Stream mengirim error: {events[-1]}"
    assert types.count("done") == 1, f"Harus ada tepat 1 event done, dapat: {types.count('done')}"
    assert types[-1] == "done", "Event done harus berada di akhir"
    assert types[:-1] and all(t == "token" for t in types[:-1]), "Sebelum done harus ada event token"

    # (c) total token positif
    done = events[-1]
    assert isinstance(done["input_tokens"], int) and isinstance(done["output_tokens"], int)
    assert done["input_tokens"] + done["output_tokens"] > 0


# ── Versi mock ───────────────────────────────────────────────────────────────
def test_stream_each_chunk_is_valid_sse_mocked(client):
    chunks, _ = collect_stream(client)
    # (a) setiap chunk yang diterima berisi event SSE yang lengkap & valid
    for chunk in chunks:
        parse_sse_stream(chunk)


def test_stream_done_event_and_tokens_mocked(client):
    _, raw = collect_stream(client)
    events = parse_sse_stream(raw)
    assert_stream_contract(events)
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Hello from the stream"


def test_stream_error_is_sent_as_sse_event(client, monkeypatch):
    """Jika model gagal, client tetap menerima event SSE (type=error), bukan koneksi putus."""

    def broken_stream(**kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(client.app.state.anthropic.messages, "stream", broken_stream)
    _, raw = collect_stream(client)
    events = parse_sse_stream(raw)
    assert events == [{"type": "error", "detail": "model unavailable"}]


# ── Versi live (API sungguhan) ───────────────────────────────────────────────
def test_stream_live(live_client):
    chunks, raw = collect_stream(live_client)
    events = parse_sse_stream(raw)  # (a) semua event valid
    assert_stream_contract(events)  # (b) done di akhir, (c) token > 0
    print(f"\n  {len(chunks)} chunk, {len(events)} event, done = {events[-1]}")
