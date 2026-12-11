# 20.6 Metrics Dashboard (Streamlit)
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 20/20.6.1_Metrics_Dashboard.py"
# atau cukup klik tombol ▶ Run di VS Code (lihat blok "self-launch" di bawah).
#
# Sumber data bisa dipilih di sidebar:
#   - Simulated           : data tiruan seperti di buku
#   - Modul 19 (SQLite)   : log interaksi asli dari backend Modul 19
#                           (/tmp/interactions.db, terisi setiap POST /v1/chat)
import random
import sqlite3
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit import runtime

# ── Self-launch: jika dijalankan dengan "python file.py" (tombol ▶ VS Code),
# jalankan ulang file ini lewat "streamlit run" supaya browser terbuka.
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
    sys.exit(stcli.main())

st.set_page_config(page_title="GenAI Metrics", page_icon="📊", layout="wide")
st.title("📊 GenAI System Metrics")

INTERACTIONS_DB = "/tmp/interactions.db"
PRICE_PER_1K_TOKENS = 0.0006  # asumsi harga rata-rata USD / 1K token (ubah sesuai model)


@dataclass
class MetricsStore:
    latencies: deque = field(default_factory=lambda: deque(maxlen=500))
    token_costs: deque = field(default_factory=lambda: deque(maxlen=500))
    eval_scores: dict = field(default_factory=lambda: defaultdict(list))
    request_count: int = 0
    error_count: int = 0


# ── Mock metrics store (replace with your real metrics backend) ──────────────
@st.cache_resource
def get_simulated_metrics() -> MetricsStore:
    store = MetricsStore()
    rng = random.Random(42)
    # Simulate historical data
    for _ in range(200):
        store.latencies.append(max(50, rng.gauss(450, 80)))
        store.token_costs.append(max(0.0, rng.gauss(0.004, 0.001)))
        store.eval_scores["faithfulness"].append(max(0.0, min(1.0, rng.gauss(0.85, 0.08))))
        store.eval_scores["answer_relevance"].append(max(0.0, min(1.0, rng.gauss(0.88, 0.06))))
        store.eval_scores["hallucination"].append(max(0.0, min(1.0, rng.gauss(0.92, 0.05))))
    store.request_count = 1420
    store.error_count = 12
    return store


@st.cache_data(ttl=10)  # baca ulang database paling cepat tiap 10 detik
def load_modul19_logs(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT session_id, tokens, latency_ms, ts FROM logs ORDER BY ts", conn
        )


def get_real_metrics(df: pd.DataFrame) -> MetricsStore:
    store = MetricsStore()
    for latency, tokens in zip(df["latency_ms"].tail(500), df["tokens"].tail(500)):
        store.latencies.append(float(latency))
        store.token_costs.append(tokens / 1000 * PRICE_PER_1K_TOKENS)
    store.request_count = len(df)
    store.error_count = 0  # log Modul 19 hanya mencatat request yang sukses
    return store


# ── Sidebar: sumber data ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("Data source")
    has_db = Path(INTERACTIONS_DB).exists()
    source = st.radio(
        "Pilih data",
        ["Simulated", "Modul 19 (SQLite)"],
        help="Modul 19 mengisi /tmp/interactions.db setiap kali POST /v1/chat dipanggil.",
    )
    if source == "Modul 19 (SQLite)" and not has_db:
        st.warning("Belum ada /tmp/interactions.db. Jalankan backend Modul 19 dan kirim beberapa chat dulu.")
        source = "Simulated"

if source == "Simulated":
    metrics = get_simulated_metrics()
else:
    logs = load_modul19_logs(INTERACTIONS_DB)
    if logs.empty:
        st.warning("Database Modul 19 masih kosong. Menampilkan data simulasi.")
        metrics = get_simulated_metrics()
    else:
        metrics = get_real_metrics(logs)
        st.caption(f"Data asli dari {INTERACTIONS_DB} · {len(logs)} interaksi · "
                   f"biaya diestimasi ${PRICE_PER_1K_TOKENS}/1K token")

latencies = list(metrics.latencies)
costs = list(metrics.token_costs)

# ── KPI row ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Requests", f"{metrics.request_count:,}")
k2.metric("Error Rate", f"{metrics.error_count / max(metrics.request_count, 1):.1%}")
k3.metric("Avg Latency", f"{sum(latencies) / len(latencies):.0f}ms" if latencies else "-")
k4.metric("Avg Cost/Request", f"${sum(costs) / len(costs):.5f}" if costs else "-")

st.divider()

# ── Latency distribution ─────────────────────────────────────────────────────
col_lat, col_eval = st.columns(2)

with col_lat:
    st.subheader("Latency Distribution (ms)")
    if latencies:
        sorted_lat = sorted(latencies)
        n = len(sorted_lat)
        p = lambda q: sorted_lat[min(int(n * q), n - 1)]  # noqa: E731 - percentile sederhana
        st.write(f"P50: **{p(0.50):.0f}ms** | P95: **{p(0.95):.0f}ms** | P99: **{p(0.99):.0f}ms**")
        bucket_size = 50 if p(0.99) < 2000 else 500  # bucket lebih besar untuk latency LLM asli
        hist = (
            pd.DataFrame({"latency_ms": sorted_lat})
            .assign(bucket=lambda df: (df["latency_ms"] // bucket_size) * bucket_size)
            .groupby("bucket")
            .size()
            .rename("requests")
        )
        st.bar_chart(hist)
    else:
        st.info("Belum ada data latency.")

# ── Eval scores ──────────────────────────────────────────────────────────────
with col_eval:
    st.subheader("Evaluation Scores (LLM-as-judge)")
    if metrics.eval_scores:
        for metric, values in metrics.eval_scores.items():
            avg = sum(values) / len(values)
            colour = "🟢" if avg >= 0.8 else "🟡" if avg >= 0.6 else "🔴"
            st.progress(avg, text=f"{colour} {metric}: {avg:.3f}")
    else:
        st.info("Skor evaluasi belum tersedia untuk data ini. Jalankan 20.4 / 20.5 untuk menghasilkan skor.")

st.divider()

# ── Cost over time ───────────────────────────────────────────────────────────
st.subheader("Cost per Request (rolling)")
window = min(20, max(1, len(costs) // 2))
cost_df = pd.DataFrame({"cost_usd": costs}).rolling(window).mean().dropna()
if cost_df.empty:
    st.info("Data biaya belum cukup untuk rolling average.")
else:
    st.line_chart(cost_df)

# ── Live refresh ─────────────────────────────────────────────────────────────
if st.button("Refresh metrics"):
    load_modul19_logs.clear()
    st.rerun()
st.caption(f"Last updated: {time.strftime('%H:%M:%S')}")
