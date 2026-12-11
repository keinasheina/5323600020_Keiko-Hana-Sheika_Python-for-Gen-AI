# src/middleware/metrics.py - 19.10 Exercise 3: Prometheus metrics
#
# Tiga metrik yang diekspos di GET /metrics (format teks Prometheus):
#   http_requests_total              Counter   label: method, path, status
#   http_request_duration_seconds    Histogram label: method, path
#   llm_tokens_total                 Counter   label: model, type (input/output)
#
# Prometheus server tinggal "scrape" URL /metrics secara berkala, lalu datanya
# bisa divisualisasikan di Grafana.
import time

from fastapi import Request
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

# Registry sendiri (bukan global default) agar tidak bentrok saat app di-reload / dites
REGISTRY = CollectorRegistry()

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
    registry=REGISTRY,
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "path"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),  # LLM call bisa puluhan detik
    registry=REGISTRY,
)

LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Total LLM tokens consumed",
    ["model", "type"],
    registry=REGISTRY,
)


def route_path(request: Request) -> str:
    """
    Pakai template route (/v1/sessions/{session_id}), bukan URL asli
    (/v1/sessions/abc123). Kalau tidak, setiap session_id membuat label baru
    dan jumlah time series Prometheus meledak (high cardinality).
    """
    route = request.scope.get("route")
    template = getattr(route, "path", None)
    if template is None:
        return "unmatched"  # 404 karena URL tidak cocok dengan route mana pun

    # FastAPI versi baru memasang router ber-prefix sebagai sub-router, sehingga
    # route.path = "/sessions/{session_id}" (tanpa "/v1"). Prefix dihitung dari
    # URL asli dikurangi bagian yang cocok dengan route.
    try:
        matched = template.format(**request.scope.get("path_params", {}))
    except (KeyError, IndexError, ValueError):
        return template
    full_path = request.scope.get("path", "")
    prefix = full_path[: -len(matched)] if matched and full_path.endswith(matched) else ""
    return prefix + template


def observe_request(request: Request, status_code: int, start: float) -> None:
    path = route_path(request)
    HTTP_REQUESTS_TOTAL.labels(request.method, path, str(status_code)).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(request.method, path).observe(time.perf_counter() - start)


def record_tokens(model: str, input_tokens: int, output_tokens: int) -> None:
    LLM_TOKENS_TOTAL.labels(model, "input").inc(input_tokens)
    LLM_TOKENS_TOTAL.labels(model, "output").inc(output_tokens)


def render_metrics() -> tuple[bytes, str]:
    """Return (body, content_type) untuk response /metrics."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
