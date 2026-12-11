# Modul 19 - FastAPI for GenAI Backends

Backend API untuk fitur LLM: chat (biasa & streaming SSE), RAG, auth API key,
rate limiting, background logging, health & metrics.

Client yang dipakai (sama seperti buku):

| Tugas | SDK | Endpoint / model |
|---|---|---|
| Chat & generate jawaban RAG | `AsyncAnthropic` | `https://api.xkiro.com` · `qwen/qwen3.8-max:free` |
| Embedding | `AsyncOpenAI` | OpenRouter · `text-embedding-3-small` |

## Peta sub-bab → file

| Sub-bab | File |
|---|---|
| 19.2 Application Structure | struktur folder ini |
| 19.3 Core Application (lifespan, CORS, timing middleware, exception handler) | `src/main.py` |
| 19.4 Request/Response Models | `src/models/requests.py`, `src/models/responses.py` |
| 19.5 Chat Endpoint with Streaming + auth | `src/routers/chat.py`, `src/services/llm.py`, `src/middleware/auth.py` |
| 19.6 RAG Endpoint | `src/routers/rag.py`, `src/services/retrieval.py` |
| 19.7 Background Tasks & Rate Limiting | `src/middleware/logging.py`, `src/middleware/rate_limit.py` |
| 19.8 Health & Metrics | `src/routers/health.py` |
| 19.9 Running and Testing | `tests/`, README ini |
| 19.10 Ex 1 – `POST /v1/embed` (maks. 100 teks) | `src/routers/embed.py`, `EmbedRequest/EmbedResponse` |
| 19.10 Ex 2 – session memory + `GET /v1/sessions/{id}` | `src/services/memory.py`, `src/routers/sessions.py`, `src/routers/chat.py` |
| 19.10 Ex 3 – Prometheus `/metrics` | `src/middleware/metrics.py`, `src/routers/health.py`, `src/main.py` |
| 19.10 Ex 4 – test streaming SSE | `tests/test_streaming.py` (+ `tests/test_exercises.py` untuk Ex 1–3) |

> `/metrics` sekarang berformat **Prometheus** (Ex 3). Versi JSON dari 19.8 dipindah ke `/metrics/summary`.
>
> **Session memory (Ex 2):** jika `session_id` dikirim, client cukup mengirim pesan
> terbarunya saja. Riwayat diambil dari server (`/tmp/sessions.db`) dan jawaban ikut disimpan.
| Konfigurasi dari environment | `src/config.py` |

```
ai_backend/
    src/
        main.py
        config.py
        routers/      chat.py · rag.py · health.py
        models/       requests.py · responses.py
        services/     llm.py · retrieval.py
        middleware/   auth.py · logging.py · rate_limit.py
    tests/            conftest.py · test_chat.py · test_rag.py
    pyproject.toml
```

## Menjalankan server

Semua perintah dijalankan dari folder **`Modul 19/ai_backend`**:

```bash
cd "Modul 19/ai_backend"

# Development - otomatis restart saat kode diubah
uvicorn src.main:app --reload --port 8000
```

Buka **http://localhost:8000/docs**: dokumentasi interaktif (Swagger UI).
Klik **Authorize**, isi `dev-key-123`, lalu coba endpoint langsung dari browser.

Production (beberapa worker):

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4
# atau dengan gunicorn (pip install gunicorn)
gunicorn src.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

> Catatan: `--workers 4` berarti 4 proses terpisah. Counter `/metrics`, rate limiter,
> dan ChromaDB in-memory TIDAK dibagi antar worker. Untuk production gunakan
> Redis / database bersama.

## Environment variable (opsional, di file .env)

| Variabel | Default | Fungsi |
|---|---|---|
| `ANTHROPIC_API_KEY` | – (wajib) | key Anthropic SDK untuk chat & generate jawaban RAG |
| `ANTHROPIC_BASE_URL` | `https://api.xkiro.com` | endpoint Anthropic SDK |
| `OPENROUTER_API_KEY` | – (wajib) | key OpenRouter untuk embedding |
| `API_KEYS` | `dev-key-123` | key yang boleh mengakses backend ini (pisahkan dengan koma) |
| `DEFAULT_MODEL` | `qwen/qwen3.8-max:free` | model default untuk chat & RAG |
| `ALLOWED_MODELS` | sama dengan `DEFAULT_MODEL` | daftar model yang boleh dipilih client (pisahkan dengan koma) |
| `RATE_LIMIT_RPM` | `60` | maksimal request per menit per API key |
| `ALLOWED_ORIGINS` | `*` | origin CORS yang diizinkan |
| `INTERACTIONS_DB` | `/tmp/interactions.db` | file SQLite log interaksi |
| `SESSIONS_DB` | `/tmp/sessions.db` | file SQLite riwayat chat per sesi (19.10 Ex 2) |
| `SESSION_CONTEXT_MESSAGES` | `20` | jumlah pesan riwayat terakhir yang ikut dikirim ke model |

## Test

```bash
pytest -v
```

Test memakai *mock* untuk Anthropic dan OpenRouter, jadi cepat, gratis, dan tidak butuh internet.

Test streaming dengan API sungguhan (19.10 Ex 4, memakai kredit):

```bash
RUN_LIVE_TESTS=1 pytest tests/test_streaming.py -v -s
```

## Contoh request dengan curl

```bash
# Health
curl http://localhost:8000/health

# Chat biasa
curl -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-123" \
  -d '{"messages": [{"role": "user", "content": "Hi!"}], "session_id": "demo-1"}'

# Chat streaming (SSE) - token muncul satu per satu
curl -X POST http://localhost:8000/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-123" \
  -d '{"messages": [{"role": "user", "content": "Count to 5 slowly."}], "stream": true}' \
  --no-buffer

# RAG: index dokumen
curl -X POST http://localhost:8000/v1/rag/index \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-123" \
  -d '{"collection_name": "knowledge_base", "documents": [
        {"text": "RRF uses 1/(k + rank) with k = 60.", "metadata": {"source": "rrf.md"}}]}'

# RAG: tanya
curl -X POST http://localhost:8000/v1/rag/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-123" \
  -d '{"query": "What is the default k in RRF?", "collection_name": "knowledge_base"}'

# Metrics (Prometheus) dan versi JSON
curl http://localhost:8000/metrics
curl http://localhost:8000/metrics/summary

# 19.10 Ex 1: embedding
curl -X POST http://localhost:8000/v1/embed \
  -H "Content-Type: application/json" -H "X-API-Key: dev-key-123" \
  -d '{"texts": ["hello", "world"]}'

# 19.10 Ex 2: lihat riwayat sesi (setelah chat dengan session_id "demo-1")
curl http://localhost:8000/v1/sessions/demo-1 -H "X-API-Key: dev-key-123"
```

## Kode status yang perlu diketahui

| Kode | Arti |
|---|---|
| 200 | sukses |
| 401 | header `X-API-Key` tidak ada / salah (buku menulis 403; FastAPI versi baru memakai 401) |
| 404 | koleksi RAG / session tidak ditemukan |
| 422 | body request tidak valid (model tidak dikenal, role salah, nama koleksi tidak valid, dll.) |
| 429 | rate limit terlampaui (lihat header `Retry-After`) |
| 500 | error tak terduga di server |
