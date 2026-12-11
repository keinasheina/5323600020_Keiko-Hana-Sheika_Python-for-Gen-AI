# 20.8 Exercise 4: Cost analytics
#
# Setiap panggilan LLM dicatat ke SQLite: model, input tokens, output tokens,
# session ID, dan biaya (USD). Lalu disediakan dua endpoint:
#   GET /analytics/cost?session_id=X   -> total biaya untuk satu sesi
#   GET /analytics/cost/daily          -> total per hari untuk 30 hari terakhir
#
# Jalankan dari folder Gen-AI-Modul:
#   python "Modul 20/20.8.4_Cost_Analytics.py"          # demo (klik ▶ juga bisa)
#   python "Modul 20/20.8.4_Cost_Analytics.py" --serve  # server di http://localhost:8000/docs
#
# LLM: Anthropic SDK lewat api.xkiro.com (qwen/qwen3.8-max:free -> biaya $0).
import os
import random
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from typing import Literal, Optional

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_MODEL = "qwen/qwen3.8-max:free"
DB_PATH = os.environ.get("COST_DB", "/tmp/cost_analytics.db")

# Harga USD per 1 JUTA token (input, output). Angka contoh - cek harga terbaru
# di halaman pricing penyedia sebelum dipakai untuk laporan sungguhan.
PRICING: dict[str, tuple[float, float]] = {
    "qwen/qwen3.8-max:free": (0.0, 0.0),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
}


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICING.get(model, (0.0, 0.0))
    return round(input_tokens / 1_000_000 * price_in + output_tokens / 1_000_000 * price_out, 8)


# ══════════════════════════════════════════════════════════════════════════════
# Penyimpanan usage di SQLite
# ══════════════════════════════════════════════════════════════════════════════
def init_db(path: str) -> None:
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS llm_usage (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                ts             REAL    NOT NULL,
                session_id     TEXT    NOT NULL,
                model          TEXT    NOT NULL,
                input_tokens   INTEGER NOT NULL,
                output_tokens  INTEGER NOT NULL,
                cost_usd       REAL    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_usage_session ON llm_usage (session_id);
            CREATE INDEX IF NOT EXISTS idx_usage_ts ON llm_usage (ts);
        """)


def record_usage(path: str, session_id: str, model: str, input_tokens: int, output_tokens: int,
                 ts: Optional[float] = None) -> float:
    cost = compute_cost(model, input_tokens, output_tokens)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO llm_usage (ts, session_id, model, input_tokens, output_tokens, cost_usd) "
            "VALUES (?,?,?,?,?,?)",
            (ts or time.time(), session_id, model, input_tokens, output_tokens, cost),
        )
    return cost


# ══════════════════════════════════════════════════════════════════════════════
# FastAPI app
# ══════════════════════════════════════════════════════════════════════════════
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1, max_length=128)
    model: str = DEFAULT_MODEL
    max_tokens: int = Field(default=512, ge=1, le=4096)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db(DB_PATH)
    app.state.llm = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], base_url="https://api.xkiro.com")
    yield
    app.state.llm.close()


app = FastAPI(title="Cost Analytics (20.8 Ex 4)", lifespan=lifespan)


@app.post("/v1/chat")
def chat(body: ChatRequest, request: Request) -> dict:
    # api.xkiro.com kadang MENGACAK teks pada mode non-stream (messages.create);
    # mode stream selalu rapi, jadi kita stream lalu gabungkan hasilnya.
    with request.app.state.llm.messages.stream(
        model=body.model,
        max_tokens=body.max_tokens,
        messages=[m.model_dump() for m in body.messages],
    ) as stream:
        text = "".join(stream.text_stream)
        usage = stream.get_final_message().usage
    cost = record_usage(DB_PATH, body.session_id, body.model, usage.input_tokens, usage.output_tokens)
    return {
        "response": text,
        "session_id": body.session_id,
        "model": body.model,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": cost,
    }


@app.get("/analytics/cost")
def session_cost(session_id: str = Query(..., min_length=1)) -> dict:
    """Total biaya untuk satu sesi, beserta rincian per model."""
    with sqlite3.connect(DB_PATH) as conn:
        calls, tin, tout, cost, first, last = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), "
            "COALESCE(SUM(cost_usd),0), MIN(ts), MAX(ts) FROM llm_usage WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        by_model = conn.execute(
            "SELECT model, COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(cost_usd) "
            "FROM llm_usage WHERE session_id = ? GROUP BY model ORDER BY SUM(cost_usd) DESC",
            (session_id,),
        ).fetchall()

    if calls == 0:
        raise HTTPException(status_code=404, detail=f"No usage recorded for session '{session_id}'.")

    return {
        "session_id": session_id,
        "calls": calls,
        "input_tokens": tin,
        "output_tokens": tout,
        "total_cost_usd": round(cost, 6),
        "first_call": datetime.fromtimestamp(first).isoformat(timespec="seconds"),
        "last_call": datetime.fromtimestamp(last).isoformat(timespec="seconds"),
        "by_model": [
            {"model": m, "calls": c, "input_tokens": i, "output_tokens": o, "cost_usd": round(s, 6)}
            for m, c, i, o, s in by_model
        ],
    }


@app.get("/analytics/cost/daily")
def daily_cost(days: int = Query(default=30, ge=1, le=365)) -> dict:
    """Total per hari untuk N hari terakhir (hari tanpa pemakaian tetap ditampilkan dengan 0)."""
    start = date.today() - timedelta(days=days - 1)
    since = datetime.combine(start, datetime.min.time()).timestamp()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT date(ts, 'unixepoch', 'localtime') AS day, COUNT(*), SUM(input_tokens), "
            "SUM(output_tokens), SUM(cost_usd) FROM llm_usage WHERE ts >= ? GROUP BY day",
            (since,),
        ).fetchall()
    by_day = {d: (c, i, o, s) for d, c, i, o, s in rows}

    daily = []
    for offset in range(days):
        day = (start + timedelta(days=offset)).isoformat()
        c, i, o, s = by_day.get(day, (0, 0, 0, 0.0))
        daily.append({"date": day, "calls": c, "input_tokens": i, "output_tokens": o, "cost_usd": round(s, 6)})

    return {
        "days": days,
        "from": start.isoformat(),
        "to": date.today().isoformat(),
        "total_calls": sum(d["calls"] for d in daily),
        "total_cost_usd": round(sum(d["cost_usd"] for d in daily), 6),
        "daily": daily,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Demo
# ══════════════════════════════════════════════════════════════════════════════
def seed_history(days: int = 35) -> None:
    """Data contoh pemakaian 35 hari terakhir dari beberapa sesi & model (tanpa memanggil LLM)."""
    rng = random.Random(42)
    sessions = ["alice-01", "budi-02", "citra-03"]
    paid_models = ["claude-sonnet-4-5", "claude-haiku-4-5", "openai/gpt-4o", "openai/gpt-4o-mini"]
    now = datetime.now()
    for d in range(1, days + 1):
        for _ in range(rng.randint(0, 6)):  # beberapa hari kosong (0 panggilan)
            ts = (now - timedelta(days=d, hours=rng.randint(0, 20))).timestamp()
            record_usage(DB_PATH, rng.choice(sessions), rng.choice(paid_models),
                         rng.randint(300, 3000), rng.randint(50, 800), ts=ts)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        import uvicorn

        print("Server: http://localhost:8000/docs  (Ctrl + C untuk berhenti)")
        uvicorn.run(app, host="127.0.0.1", port=8000)
        sys.exit(0)

    from fastapi.testclient import TestClient

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)  # demo selalu mulai dari database kosong
    init_db(DB_PATH)
    seed_history()
    print("1. Riwayat contoh 35 hari dimasukkan (sesi alice-01, budi-02, citra-03; model berbayar).")

    with TestClient(app) as client:
        r = client.post("/v1/chat", json={
            "session_id": "keiko-demo",
            "messages": [{"role": "user", "content": "In one sentence, what is RAG?"}],
        }).json()
        print(f"2. POST /v1/chat (live) -> {r['input_tokens']} in / {r['output_tokens']} out "
              f"tokens, biaya ${r['cost_usd']} (model gratis)\n   {r['response'][:100]}")

        print("\n3. GET /analytics/cost?session_id=alice-01")
        s = client.get("/analytics/cost", params={"session_id": "alice-01"}).json()
        print(f"   {s['calls']} panggilan, {s['input_tokens']:,} in / {s['output_tokens']:,} out, "
              f"total ${s['total_cost_usd']:.4f}")
        for m in s["by_model"]:
            print(f"     - {m['model']:<20} {m['calls']:>3} calls  ${m['cost_usd']:.4f}")

        k = client.get("/analytics/cost", params={"session_id": "keiko-demo"}).json()
        print(f"\n   GET /analytics/cost?session_id=keiko-demo -> {k['calls']} panggilan, ${k['total_cost_usd']}")
        print(f"   GET /analytics/cost?session_id=tidak-ada -> "
              f"{client.get('/analytics/cost', params={'session_id': 'tidak-ada'}).status_code}")
        print(f"   GET /analytics/cost (tanpa session_id) -> {client.get('/analytics/cost').status_code}")

        print("\n4. GET /analytics/cost/daily (30 hari terakhir, 7 baris terakhir):")
        d = client.get("/analytics/cost/daily").json()
        for row in d["daily"][-7:]:
            bar = "█" * int(row["cost_usd"] * 400)
            print(f"   {row['date']}  {row['calls']:>2} calls  ${row['cost_usd']:.4f}  {bar}")
        print(f"   Total 30 hari: {d['total_calls']} panggilan, ${d['total_cost_usd']:.4f} "
              f"({len(d['daily'])} baris, {d['from']} s/d {d['to']})")
