# 20.2 Structured Logging (tanpa API key)
#
# Tiga pilar observability: Logs, Traces, Metrics. File ini membahas Logs.
# Log ditulis sebagai JSON satu baris supaya mudah dicari & difilter oleh
# log aggregator (Datadog, CloudWatch, Grafana Loki, dll.).
#
# Jalankan dari folder Gen-AI-Modul:
#   python "Modul 20/20.2.1_Structured_Logging.py"
import json
import logging
import sys
import time
import uuid
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.testclient import TestClient


class JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON for log aggregators (Datadog, CloudWatch, etc.)."""

    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)

        # Merge any extra fields passed via extra={}
        skip = {
            "msg", "args", "levelname", "levelno", "pathname", "filename",
            "module", "exc_info", "exc_text", "stack_info", "lineno",
            "funcName", "created", "msecs", "relativeCreated", "thread",
            "threadName", "processName", "process", "name", "message", "taskName",
        }
        for k, v in record.__dict__.items():
            if k not in skip:
                base[k] = v
        # default=str: nilai yang tidak bisa jadi JSON (datetime, objek) diubah ke string
        return json.dumps(base, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers = []
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    # Library httpx (dipakai TestClient) terlalu "berisik" di level INFO
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


log = logging.getLogger("ai_backend")


# Attach as middleware
async def log_requests(request: Request, call_next: Callable) -> Response:
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    log.info(
        "Request started",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
        },
    )
    try:
        response = await call_next(request)
    except Exception:
        # Tambahan dari buku: error tetap tercatat lengkap dengan request_id
        log.exception("Request failed", extra={"request_id": request_id, "path": request.url.path})
        raise
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    log.info(
        "Request completed",
        extra={
            "request_id": request_id,
            "status_code": response.status_code,
            "latency_ms": elapsed,
        },
    )
    response.headers["X-Request-ID"] = request_id  # client bisa melaporkan ID ini saat ada masalah
    return response


# ── Demo: app FastAPI kecil dengan middleware log_requests ───────────────────
if __name__ == "__main__":
    configure_logging("INFO")

    app = FastAPI()
    app.middleware("http")(log_requests)

    @app.get("/hello")
    async def hello(name: str = "Keiko"):
        log.info("Greeting user", extra={"user_name": name, "feature": "hello"})
        return {"message": f"Hello, {name}!"}

    @app.get("/missing")
    async def missing():
        raise HTTPException(status_code=404, detail="Not here")

    @app.get("/crash")
    async def crash():
        return 1 / 0

    print("=== Log JSON (satu baris per event) ===")
    client = TestClient(app, raise_server_exceptions=False)
    client.get("/hello", params={"name": "Budi"})
    client.get("/missing")
    client.get("/crash")

    # Contoh log manual dengan field tambahan
    log.warning("LLM call slow", extra={"model": "openai/gpt-4o-mini", "latency_ms": 8123.4, "retry": 1})

    print("\nTips: simpan output ke file lalu filter dengan jq, misalnya:")
    print('  python "Modul 20/20.2.1_Structured_Logging.py" | grep "^{" | jq \'select(.status_code >= 400)\'')
