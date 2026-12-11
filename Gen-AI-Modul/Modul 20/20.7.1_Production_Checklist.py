# 20.7 Production Checklist (tanpa API key)
#
# Run this as part of your CI/CD pipeline before deploying.
#
# Jalankan dari folder Gen-AI-Modul:
#   python "Modul 20/20.7.1_Production_Checklist.py"            # cetak checklist (versi buku)
#   python "Modul 20/20.7.1_Production_Checklist.py" --scan     # + cek otomatis backend Modul 19
#   python "Modul 20/20.7.1_Production_Checklist.py" --scan PATH
import re
import sys
from pathlib import Path

CHECKLIST = [
    # Security
    ("No hardcoded API keys", "Scan all .py files for 'sk-' and 'sk-ant-' patterns"),
    ("All secrets via environment variables", "Check os.environ usage, no direct string keys"),
    ("API key validation on all endpoints", "Every route uses Depends(verify_api_key)"),
    ("Rate limiting enabled", "RateLimiter attached to all public endpoints"),
    ("CORS origin whitelist set", "allow_origins is not ['*'] in production"),
    # Reliability
    ("Retry with exponential backoff", "LLM calls wrapped in retry decorator"),
    ("Timeout on all API calls", "httpx/anthropic client has timeout set"),
    ("Circuit breaker for external deps", "Check for tenacity or similar"),
    ("Health endpoint returns 200", "GET /health returns {status: 'ok'}"),
    ("Graceful shutdown in lifespan", "Resources closed in lifespan yield block"),
    # Observability
    ("Structured JSON logging", "All loggers use JSONFormatter"),
    ("Request tracing", "trace_id propagated through all log entries"),
    ("Metrics endpoint", "GET /metrics returns request counts and latencies"),
    ("Error rates alerted", "Alert if error rate > 1% in any 5-minute window"),
    # Evaluation
    ("Baseline eval scores recorded", "baselines/eval_baseline.json exists"),
    ("Regression tests in CI", "pytest tests/eval/ runs on every PR"),
    ("Hallucination check enabled", "eval_hallucination called on sampled responses"),
    # Performance
    ("LLM clients are async", "Using AsyncAnthropic / AsyncOpenAI"),
    ("Embeddings cached", "Identical texts not re-embedded"),
    ("Vector DB indices built", "HNSW indices not rebuilt on every query"),
    ("Response streaming enabled", "StreamingResponse used for chat endpoints"),
]


def print_checklist() -> None:
    print("=" * 60)
    print("PRODUCTION READINESS CHECKLIST")
    print("=" * 60)
    for i, (item, detail) in enumerate(CHECKLIST, 1):
        print(f"  [ ] {i:02d}. {item}")
        print(f"         → {detail}")
    print("=" * 60)
    print(f"  Total checks: {len(CHECKLIST)}")


# ══════════════════════════════════════════════════════════════════════════════
# Tambahan: pemeriksaan otomatis sederhana (berbasis pencarian teks di kode)
# ══════════════════════════════════════════════════════════════════════════════
KEY_PATTERN = re.compile(r"""["'](sk-(?:ant-|or-)?[A-Za-z0-9_\-]{16,})["']""")


def _sources(root: Path) -> dict[Path, str]:
    return {
        p: p.read_text(encoding="utf-8", errors="ignore")
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts and ".venv" not in p.parts
    }


def scan_project(root: Path) -> dict[str, tuple[str, str]]:
    """Return {nama item: (status, keterangan)}; status = PASS / FAIL / MANUAL."""
    files = _sources(root)
    code = "\n".join(files.values())
    has = lambda pattern: re.search(pattern, code) is not None  # noqa: E731

    results: dict[str, tuple[str, str]] = {}

    # Jangan tampilkan isi key, hanya lokasinya
    leaks = [
        f"{p.relative_to(root)}:{code_line}"
        for p, text in files.items()
        for code_line, line in enumerate(text.splitlines(), 1)
        if KEY_PATTERN.search(line)
    ]
    results["No hardcoded API keys"] = ("FAIL", f"ditemukan di {leaks}") if leaks else ("PASS", "tidak ada pola sk-... di kode")
    results["All secrets via environment variables"] = (
        ("PASS", "memakai os.environ") if has(r"os\.environ") else ("FAIL", "os.environ tidak ditemukan")
    )

    routers = [t for p, t in files.items() if "routers" in p.parts and "APIRouter" in t]
    protected = all(("verify_api_key" in t or "rate_limit_dep" in t) for t in routers if "/v1" in t or "@router.post" in t)
    results["API key validation on all endpoints"] = (
        ("PASS", "router POST memakai verify_api_key/rate_limit_dep") if routers and protected else ("MANUAL", "cek manual")
    )
    results["Rate limiting enabled"] = ("PASS", "RateLimiter ditemukan") if has(r"class RateLimiter") else ("FAIL", "tidak ada rate limiter")
    results["CORS origin whitelist set"] = (
        ("FAIL", 'default ALLOWED_ORIGINS masih "*" - set env ALLOWED_ORIGINS saat production')
        if has(r"ALLOWED_ORIGINS\", \"\*\"") or has(r"allow_origins=\[\"\*\"\]")
        else ("PASS", "origin tidak di-hardcode '*'")
    )
    results["Retry with exponential backoff"] = (
        ("PASS", "tenacity/retry ditemukan") if has(r"tenacity|@retry|max_retries") else ("FAIL", "belum ada retry eksplisit")
    )
    results["Timeout on all API calls"] = ("PASS", "timeout diset") if has(r"timeout\s*=") else ("FAIL", "client tanpa timeout eksplisit")
    results["Circuit breaker for external deps"] = (
        ("PASS", "circuit breaker ditemukan") if has(r"circuit|pybreaker") else ("FAIL", "belum ada circuit breaker")
    )
    results["Health endpoint returns 200"] = ("PASS", "/health ada") if has(r"[\"']/health[\"']") else ("FAIL", "tidak ada /health")
    results["Graceful shutdown in lifespan"] = (
        ("PASS", "lifespan + close()") if has(r"lifespan") and has(r"\.close\(\)") else ("FAIL", "tidak ada lifespan shutdown")
    )
    results["Structured JSON logging"] = ("PASS", "JSONFormatter ada") if has(r"JSONFormatter") else ("FAIL", "belum memakai JSONFormatter (lihat 20.2)")
    results["Request tracing"] = ("PASS", "trace_id ada") if has(r"trace_id") else ("FAIL", "belum ada tracing (lihat 20.3)")
    results["Metrics endpoint"] = ("PASS", "/metrics ada") if has(r"[\"']/metrics[\"']") else ("FAIL", "tidak ada /metrics")
    results["Error rates alerted"] = ("MANUAL", "diatur di sistem monitoring (Prometheus Alertmanager / Grafana)")
    results["Baseline eval scores recorded"] = (
        ("PASS", "baseline ditemukan") if list(root.rglob("eval_baseline.json")) else ("FAIL", "baselines/eval_baseline.json belum ada (lihat 20.5)")
    )
    results["Regression tests in CI"] = (
        ("PASS", "tests/eval ada") if (root / "tests" / "eval").exists() else ("FAIL", "belum ada tests/eval/")
    )
    results["Hallucination check enabled"] = (
        ("PASS", "eval_hallucination dipakai") if has(r"eval_hallucination") else ("FAIL", "belum ada (lihat 20.4)")
    )
    results["LLM clients are async"] = ("PASS", "AsyncAnthropic/AsyncOpenAI") if has(r"AsyncAnthropic|AsyncOpenAI") else ("FAIL", "client sinkron")
    results["Embeddings cached"] = ("PASS", "cache ditemukan") if has(r"lru_cache|embedding_cache|cache_embed") else ("FAIL", "embedding selalu dihitung ulang")
    results["Vector DB indices built"] = ("PASS", "ChromaDB HNSW dibuat sekali di lifespan") if has(r"hnsw") else ("MANUAL", "cek manual")
    results["Response streaming enabled"] = ("PASS", "StreamingResponse ada") if has(r"StreamingResponse") else ("FAIL", "tidak ada streaming")
    return results


def print_scan(root: Path) -> int:
    results = scan_project(root)
    icon = {"PASS": "✅", "FAIL": "❌", "MANUAL": "📝"}
    print("\n" + "=" * 60)
    print(f"AUTOMATED SCAN: {root}")
    print("=" * 60)
    for i, (item, _) in enumerate(CHECKLIST, 1):
        status, note = results.get(item, ("MANUAL", "cek manual"))
        print(f"  {icon[status]} {i:02d}. {item:<40} {note}")
    counts = {s: sum(1 for v in results.values() if v[0] == s) for s in icon}
    print("=" * 60)
    print(f"  PASS {counts['PASS']} · FAIL {counts['FAIL']} · MANUAL {counts['MANUAL']}")
    return counts["FAIL"]


if __name__ == "__main__":
    print_checklist()

    if "--scan" in sys.argv:
        idx = sys.argv.index("--scan")
        default = Path(__file__).resolve().parent.parent / "Modul 19" / "ai_backend"
        target = Path(sys.argv[idx + 1]) if len(sys.argv) > idx + 1 else default
        failures = print_scan(target)
        # Di CI/CD: exit code != 0 bisa dipakai untuk menahan deploy
        sys.exit(1 if failures else 0)
